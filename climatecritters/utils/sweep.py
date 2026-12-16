"""Parameter / forcing / configuration / initial-condition sweeps over a Model.

Running a single model/parameter combination is already well supported
(`Model.integrate`, `set_param_value`, `register_forcing`, `param_values`).
This module adds the missing piece: running a *sweep* -- varying one or more
control parameters, forcings, constructor-level configuration options, or
initial conditions across a grid of combinations, holding onto the outputs,
and letting a caller browse/filter which combinations they actually care
about.

Two objects: `SweepSpec` is a plain, inert description of the sweep; `Sweep`
owns everything stateful -- validating the spec against the model, building
the combination catalog, running combinations, and storing/serving results.
`Sweep` can be built directly from `SweepSpec`'s fields as keyword arguments
(``Sweep(model_cls, sweep=..., t_span=..., y0=...)``), with no need to
construct a `SweepSpec` first -- or from a `SweepSpec` built ahead of time
(``Sweep(spec)``), when the spec itself is worth keeping around (reused,
logged, rebuilt per batch). See `Sweep.__init__`.

The `sweep` dict is flat and classified automatically by introspecting the
model, not by the caller tagging each key:

===========================================  ==================
check                                         classification
===========================================  ==================
list elements are `Forcing`, key in           registered-forcing axis
``forcing_spec``
list elements are `Forcing`, key not in       forcing axis
``forcing_spec``
key exists in ``model.param_values``          parameter axis
key exists in ``model_cls.__init__``          configuration axis
neither                                       ``ValueError``
===========================================  ==================

A key valid both as a `param_values` entry and a constructor keyword (true of
every current model_critter) resolves to **parameter**, since that is the
model's own declared runtime-sweepable set.

A `Forcing`-valued axis is, by default, passed straight to the constructor,
exactly like a plain value -- this already covers "replacement" forcings on a
*parameter*, since `Model._resolve_param` resolves a `Forcing`-valued
``param_values`` entry itself, no `register_forcing` call involved. It cannot
express anything `register_forcing` can: additive composition on top of a
base value, or any forcing on a *state* variable (state variables have no
constructor-keyword equivalent at all). For those, name the axis's key in
`SweepSpec.forcing_spec` instead -- a key present there routes that axis
through `model.register_forcing(target, forcing, attachment_style=..., timing=...)`
on each freshly constructed instance, right before `integrate()`, instead of
passing it to the constructor. `forcing_spec[key]` is a plain dict of
``attachment_style``/``timing``/``targets`` (every one optional): attachment_style
and timing are forwarded as-is (`register_forcing` resolves its own defaults
from whatever's given, e.g. timing forced to ``"pre"`` for a parameter,
required for additive state); ``targets`` names which variable(s)
`register_forcing` is called on, defaulting to ``[key]`` -- the ordinary case,
where the axis key already *is* the target's name.

An axis's values are ordinarily bare `Forcing` instances (one `register_forcing`
call per combo), but may instead be **tuples** of `Forcing` -- same length on
every value -- when several targets need *correlated* forcings built from the
same underlying thing (e.g. two noise signals derived from one seed). A
tuple-valued axis always needs a `forcing_spec` entry with an explicit
``targets`` list matching the tuple length; `Sweep` zips the tuple against
``targets`` (one `register_forcing` call per pair) rather than crossing them
as independent axes -- the same reason a swept `y0` is a list of whole vectors,
not independently swept components.

A model instance never holds a pending ``t_span``/``y0``/``method`` -- those
only exist as `Model.integrate`'s call arguments -- so they live as named
`SweepSpec` fields rather than `sweep` dict keys. Each may still be swept:
give it a *list* of its natural shape (a list of ``y0`` vectors, ``t_span``
tuples, or method strings) instead of a single instance, and it becomes an
additional axis in the same catalog, detected by shape (are its elements
themselves sequences, or scalars?) rather than by name. This is how an
ensemble of initial conditions is swept -- e.g. 21 initial conditions x 3
forcing values becomes one 63-row catalog rather than 21 separate `Sweep`
objects.

Every combination gets its own freshly constructed model instance, never a
mutated, reused one -- some ``dydt`` implementations mutate instance state
(see `climatecritters.utils.bifurcation`'s ``_prime_bookkeeping`` for a
concrete precedent), so reuse is not safe in general.

The catalog is a navigational "card catalog," not a results store: each row
gets a stable ``run_id`` -- a hash of the combination's own values, not the
row index, so filtering or reordering never changes ids -- and only ever
grows a ``status`` column (``pending``/``done``/``error``). It never holds
output objects; those live in the results store, looked up by ``run_id``.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import pickle
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from climatecritters.core.forcing import Forcing

__all__ = [
    'SweepSpec',
    'Sweep',
    'extract_metrics',
]


@dataclass
class SweepSpec:
    """Declarative description of a sweep; does no validation on its own.

    Parameters
    ----------
    model_cls : type
        A `climatecritters.core.model.Model` subclass. A fresh instance is
        constructed for every combination.
    sweep : dict
        Flat mapping of ``key -> list of values``, classified automatically
        by `Sweep` into parameter, forcing, or configuration axes.
    t_span : tuple
        Passed to `Model.integrate` for every combination, unless given as a
        *list* of tuples, in which case it becomes a swept axis too.
    y0 : list
        Initial state vector, passed to `Model.integrate`. Given as a list of
        vectors (one per combination) instead of a single vector, it becomes
        a swept axis -- this is how an initial-condition ensemble is swept.
    method : str, default "RK45"
        Integration method, passed to `Model.integrate`. Given as a list of
        strings, it becomes a swept axis.
    base_kwargs : dict, optional
        Constructor kwargs shared by every combination, merged with that
        combination's own swept parameter/forcing/configuration values.
    solver_kwargs : dict, optional
        Forwarded to `Model.integrate`'s own ``kwargs=`` parameter (e.g.
        ``t_eval``, ``rtol``, ``atol``).
    forcing_spec : dict, optional
        Routes a `Forcing`-valued `sweep` axis through `Model.register_forcing`
        instead of the constructor. Maps ``sweep`` key -> a plain dict of
        ``{"attachment_style": ..., "timing": ..., "targets": ...}`` (every key
        optional; ``attachment_style``/``timing`` forward to `register_forcing`,
        which resolves its own defaults; ``targets`` names which variable(s) to
        call it on, defaulting to ``[key]``). A key not present here keeps the
        default behavior: its `Forcing` values are passed straight to the
        constructor. Required (not just permitted) for any axis targeting a
        *state* variable, since state variables have no constructor-keyword
        equivalent at all -- and for any axis whose values are *tuples* of
        `Forcing` (correlated forcings for multiple targets from one combo),
        where ``targets`` must be given explicitly, matching the tuple length.
    """

    model_cls: type
    sweep: dict
    t_span: tuple
    y0: list
    method: str = "RK45"
    base_kwargs: dict = field(default_factory=dict)
    solver_kwargs: dict = field(default_factory=dict)
    forcing_spec: dict = field(default_factory=dict)


RUN_CONFIG_FIELDS = ("y0", "t_span", "method")


def _is_sequence(value):
    return hasattr(value, "__len__") and not isinstance(value, str)


def _is_swept_shape(value):
    """True if `value` holds several per-combination values (each itself a
    sequence -- a vector or tuple), rather than being one instance of that
    shape."""
    return _is_sequence(value) and len(value) > 0 and all(_is_sequence(el) for el in value)


def _is_forcing_axis(values):
    return len(values) > 0 and all(isinstance(v, Forcing) for v in values)


def _is_forcing_tuple_axis(values):
    """True if every value is a tuple/list of `Forcing`, all the same length
    (>= 1) -- the shape used for correlated forcings on multiple targets."""
    if not values or not isinstance(values[0], (tuple, list)):
        return False
    n = len(values[0])
    return n > 0 and all(
        isinstance(v, (tuple, list)) and len(v) == n and all(isinstance(f, Forcing) for f in v)
        for v in values
    )


def _axis_label(value):
    """Catalog-display / hash identity for a forcing axis value -- a plain
    Forcing's own label, or, for a tuple-valued (multi-target) axis, its
    elements' labels joined, so two different tuples never collide."""
    if isinstance(value, (tuple, list)):
        return "+".join(str(f.label) for f in value)
    return value.label


_FORCING_SPEC_SUBKEYS = {"attachment_style", "timing", "targets"}


def _combo_token(key, value, kind):
    if kind in ("forcing", "registered_forcing"):
        # attachment_style/timing (when kind is "registered_forcing") are fixed
        # per axis -- declared once in SweepSpec.forcing_spec, not per value --
        # so, unlike the Forcing's own label, they never vary between combos and
        # don't need to be part of the hash.
        return f"{key}={kind}:{_axis_label(value)}"
    return f"{key}={value!r}"


def _combo_hash(combo, axes):
    parts = [_combo_token(k, combo[k], axes[k][0]) for k in sorted(combo)]
    digest = hashlib.sha1("|".join(parts).encode()).hexdigest()
    return digest[:12]


def _run_one(model_cls, model_kwargs, t_span, y0, method, solver_kwargs, registered_forcings=()):
    """Run a single combination; never raises -- failures come back as data.

    A module-level function (not a `Sweep` method) so `joblib.Parallel`'s
    ``loky`` backend can ship it to a worker process: ``loky`` pickles work
    with `cloudpickle`, which (unlike plain pickle) can serialize a
    `Forcing` built from a `ForcingSequence`, since ``model_kwargs`` may
    carry one as a forcing-axis value. Catching the exception here, rather
    than letting it propagate, keeps one bad combination from aborting the
    whole batch -- matching `Sweep.submit`'s sequential-path behavior.

    ``registered_forcings`` is a list of ``(var_name, forcing, attachment_style,
    timing)`` tuples, applied via ``model.register_forcing(...)`` on the freshly
    constructed instance, after construction and before ``integrate()`` -- this is
    how a `SweepSpec.forcing_spec` entry (see module docstring) gets attached.
    """
    try:
        model = model_cls(**model_kwargs)
        for var_name, forcing, attachment_style, timing in registered_forcings:
            model.register_forcing(var_name, forcing, attachment_style=attachment_style, timing=timing)
        output = model.integrate(t_span=t_span, y0=y0, method=method, kwargs=solver_kwargs)
        return "done", output, None
    except Exception as exc:
        return "error", None, str(exc)


class Sweep:
    """Validates a `SweepSpec`, builds the combination catalog, and runs it.

    Two ways to construct one -- both end up with the same `self.spec`:

    - ``Sweep(spec)`` / ``Sweep(spec=spec)``, passing a `SweepSpec` built
      ahead of time. Worth it when the spec itself is reused or is the thing
      you want to save/log/pass around (e.g. a function that returns a
      `SweepSpec` for a batch script to rebuild per batch).
    - ``Sweep(model_cls, sweep=..., t_span=..., y0=..., ...)``, passing
      `SweepSpec`'s fields directly as keyword arguments (`model_cls` itself
      may be positional or keyword). `Sweep` builds the `SweepSpec`
      internally. This is the ordinary path -- no need to learn `SweepSpec`
      at all to create and `submit()` a sweep.

    Parameters
    ----------
    model_cls : type or SweepSpec
        A `climatecritters.core.model.Model` subclass (first form above), or
        a `SweepSpec` passed positionally (second form, same as ``spec=``).
    spec : SweepSpec, optional
        Equivalent to passing a `SweepSpec` as `model_cls` above. Mutually
        exclusive with `model_cls` and with the other keyword arguments.
    sweep, t_span, y0, method, base_kwargs, solver_kwargs, forcing_spec
        Same meaning as the identically-named `SweepSpec` fields; see there.
        Required (no default) when constructing via `model_cls`: `sweep`,
        `t_span`, `y0`.

    Attributes
    ----------
    catalog : pandas.DataFrame
        One row per combination: ``run_id``, one column per swept axis
        (forcing and registered-forcing axes show the `Forcing`'s ``label``,
        not its repr), and a ``status`` column (``pending``/``done``/``error``).
        Never holds output objects -- look those up with `get`.

    Examples
    --------
    ```python
    import matplotlib.pyplot as plt
    import climatecritters as cc
    from climatecritters.model_critters.stommel import Stommel

    sweep = cc.Sweep(
        Stommel,
        sweep={"E": [0.2, 0.25, 0.3]},
        t_span=(0, 80), y0=[1.0, 0.0],
        base_kwargs={"lambda_T": 5.0, "lambda_S": 0.2},
    )
    sweep.submit()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for run_id, output in sweep.get().items():
        e = sweep.catalog.loc[sweep.catalog["run_id"] == run_id, "E"].iloc[0]
        ax.plot(output.time, output.diagnostic_variables["q"], label=f"E={e}")
    ax.set_xlabel("time")
    ax.set_ylabel("q")
    ax.legend()
    plt.savefig('docs/reference/figures/Sweep_example.png',
                dpi=150, bbox_inches='tight')
    ```

    See `SweepPlot` for a grid-of-subplots, hue-aware way to look at a
    larger `Sweep`'s runs without hand-rolling the loop above.
    """

    def __init__(self, model_cls=None, *, spec: SweepSpec = None, sweep=None, t_span=None,
                 y0=None, method="RK45", base_kwargs=None, solver_kwargs=None, forcing_spec=None):
        if isinstance(model_cls, SweepSpec):
            if spec is not None:
                raise TypeError("Sweep() got a SweepSpec positionally and spec= -- pass only one.")
            spec = model_cls
        elif model_cls is not None:
            if spec is not None:
                raise TypeError("Sweep() got model_cls positionally and spec= -- pass only one.")
            missing = [name for name, value in (("sweep", sweep), ("t_span", t_span), ("y0", y0))
                       if value is None]
            if missing:
                raise TypeError(
                    f"Sweep(model_cls, ...) is missing required keyword argument(s) {missing}."
                )
            spec = SweepSpec(
                model_cls=model_cls,
                sweep=sweep,
                t_span=t_span,
                y0=y0,
                method=method,
                base_kwargs=base_kwargs or {},
                solver_kwargs=solver_kwargs or {},
                forcing_spec=forcing_spec or {},
            )
        elif spec is None:
            raise TypeError(
                "Sweep() requires either a SweepSpec (positionally or via spec=) or "
                "model_cls (positionally or via model_cls=) plus sweep/t_span/y0."
            )

        self.spec = spec
        self._axes = self._classify(spec)
        self._combos: dict[str, dict] = {}
        self._results: dict[str, Any] = {}
        self.catalog = self._build_catalog()

    # ------------------------------------------------------------------ #
    # validation / classification
    # ------------------------------------------------------------------ #
    def _classify(self, spec: SweepSpec) -> dict:
        model_cls = spec.model_cls
        try:
            probe = model_cls(**spec.base_kwargs)
        except Exception as exc:
            raise ValueError(
                f"Could not construct a probe {model_cls.__name__}(**{spec.base_kwargs!r}) "
                f"to validate the sweep: {exc}"
            ) from exc

        reserved = sorted(set(RUN_CONFIG_FIELDS) & set(spec.sweep))
        if reserved:
            raise ValueError(
                f"Sweep key(s) {reserved} collide with reserved SweepSpec run-config "
                f"fields; to sweep y0/t_span/method, give that SweepSpec field itself a "
                f"list (of vectors/tuples/strings) instead of a sweep-dict key."
            )

        param_keys = set(probe.param_values.keys())
        ctor_keys = set(inspect.signature(model_cls.__init__).parameters) - {"self"}
        state_keys = set(probe.state_variables_names)

        axes = {}
        forcing_spec_used = set()
        for key, raw_values in spec.sweep.items():
            values = list(raw_values)
            if not values:
                raise ValueError(f"Sweep axis '{key}' has no values.")

            is_tuple_axis = _is_forcing_tuple_axis(values)
            if _is_forcing_axis(values) or is_tuple_axis:
                self._validate_forcing_labels(key, values)
                if key in spec.forcing_spec:
                    entry = spec.forcing_spec[key]
                    n_values = len(values[0]) if is_tuple_axis else 1
                    if "targets" not in entry:
                        if is_tuple_axis:
                            raise ValueError(
                                f"forcing_spec['{key}']: 'targets' is required when the axis "
                                f"holds tuples of Forcing (length {n_values}) -- name which "
                                f"variable each position of the tuple is for."
                            )
                        targets = [key]
                    else:
                        targets = list(entry["targets"])
                        if len(targets) != n_values:
                            raise ValueError(
                                f"forcing_spec['{key}']['targets'] has {len(targets)} entries "
                                f"but the axis's values are tuples of length {n_values} -- "
                                f"these must match."
                            )
                    unknown = [t for t in targets if not (t in param_keys or t in state_keys)]
                    if unknown:
                        valid = sorted(param_keys | state_keys)
                        raise ValueError(
                            f"forcing_spec['{key}']['targets'] names {unknown}: not in "
                            f"param_values and not a state variable of {model_cls.__name__}. "
                            f"Valid targets: {valid}"
                        )
                    axes[key] = ("registered_forcing", values)
                    forcing_spec_used.add(key)
                elif is_tuple_axis:
                    raise ValueError(
                        f"Sweep axis '{key}' holds tuples of Forcing -- these always need a "
                        f"SweepSpec.forcing_spec entry naming 'targets' (there's no single "
                        f"constructor keyword a tuple could be passed to)."
                    )
                elif key in state_keys and key not in ctor_keys:
                    raise ValueError(
                        f"Sweep axis '{key}' targets a state variable, which has no "
                        f"constructor-keyword equivalent -- add an entry for '{key}' to "
                        f"SweepSpec.forcing_spec (e.g. {{'attachment_style': 'additive', "
                        f"'timing': 'pre'}}) so it's applied via model.register_forcing() "
                        f"instead of passed to the constructor."
                    )
                else:
                    axes[key] = ("forcing", values)
            elif key in param_keys:
                # A key valid both as a param_values entry AND a constructor
                # kwarg (true of every current model_critter) resolves to
                # "parameter": the model's own declared runtime-sweepable set.
                axes[key] = ("parameter", values)
            elif key in ctor_keys:
                axes[key] = ("configuration", values)
            elif key in state_keys:
                raise ValueError(
                    f"Sweep axis '{key}' targets a state variable, which has no "
                    f"constructor-keyword equivalent -- its values must be `Forcing` "
                    f"instances, with a matching entry in SweepSpec.forcing_spec, so "
                    f"it's applied via model.register_forcing() instead of passed to "
                    f"the constructor."
                )
            else:
                valid = sorted(param_keys | ctor_keys)
                raise ValueError(
                    f"Unknown sweep key '{key}': not a Forcing-valued axis, not in "
                    f"param_values, and not a constructor keyword of {model_cls.__name__}. "
                    f"Valid keys: {valid}"
                )

        unused = set(spec.forcing_spec) - forcing_spec_used
        if unused:
            raise ValueError(
                f"forcing_spec key(s) {sorted(unused)} don't match any Forcing-valued "
                f"'sweep' axis. Every forcing_spec key must also be a 'sweep' key whose "
                f"values are all Forcing instances."
            )
        for key, attach_kwargs in spec.forcing_spec.items():
            bad = set(attach_kwargs) - _FORCING_SPEC_SUBKEYS
            if bad:
                raise ValueError(
                    f"forcing_spec['{key}'] has unknown key(s) {sorted(bad)}; only "
                    f"{sorted(_FORCING_SPEC_SUBKEYS)} are forwarded to register_forcing()."
                )

        if _is_swept_shape(spec.y0):
            axes["y0"] = ("run_config", [tuple(v) for v in spec.y0])
        if _is_swept_shape(spec.t_span):
            axes["t_span"] = ("run_config", [tuple(v) for v in spec.t_span])
        if _is_sequence(spec.method):
            axes["method"] = ("run_config", list(spec.method))

        return axes

    @staticmethod
    def _validate_forcing_labels(key, values):
        """Works for both plain-Forcing and tuple-of-Forcing axes: every
        Forcing (each tuple element, for a tuple axis) needs its own label
        set, and the axis's *combined* labels (see `_axis_label`) must be
        distinct -- that combined string is what the catalog displays and
        what `run_id` hashing keys off.
        """
        def elements(v):
            return v if isinstance(v, (tuple, list)) else (v,)

        if any(f.label is None for v in values for f in elements(v)):
            raise ValueError(
                f"Sweep axis '{key}': every Forcing must have `label` set to be used "
                "in a sweep (pass label=... when constructing it)."
            )
        labels = [_axis_label(v) for v in values]
        if len(set(labels)) != len(labels):
            dupes = sorted({l for l in labels if labels.count(l) > 1})
            raise ValueError(
                f"Sweep axis '{key}': Forcing labels must be distinct within an axis; "
                f"duplicate label(s) {dupes}. Pass a distinct label=... to disambiguate."
            )

    # ------------------------------------------------------------------ #
    # catalog
    # ------------------------------------------------------------------ #
    def _build_catalog(self) -> pd.DataFrame:
        keys = list(self._axes)
        value_lists = [self._axes[k][1] for k in keys]
        rows = []
        for combo_values in itertools.product(*value_lists):
            combo = dict(zip(keys, combo_values))
            run_id = _combo_hash(combo, self._axes)
            self._combos[run_id] = combo
            row = {"run_id": run_id, "status": "pending"}
            for key, value in combo.items():
                kind = self._axes[key][0]
                row[key] = _axis_label(value) if kind in ("forcing", "registered_forcing") else value
            rows.append(row)
        return pd.DataFrame(rows, columns=["run_id", *keys, "status"])

    # ------------------------------------------------------------------ #
    # id normalization
    # ------------------------------------------------------------------ #
    def _normalize_ids(self, ids_or_df):
        if ids_or_df is None:
            return list(self._combos)
        if isinstance(ids_or_df, pd.DataFrame):
            return list(ids_or_df["run_id"])
        if isinstance(ids_or_df, str):
            return [ids_or_df]
        return list(ids_or_df)

    # ------------------------------------------------------------------ #
    # execution
    # ------------------------------------------------------------------ #
    def _run_args(self, run_id):
        combo = self._combos[run_id]
        model_kwargs = {
            **{k: v for k, v in combo.items()
               if self._axes[k][0] not in ("run_config", "registered_forcing")},
            **self.spec.base_kwargs,
        }
        registered_forcings = []
        for k, v in combo.items():
            if self._axes[k][0] != "registered_forcing":
                continue
            entry = self.spec.forcing_spec[k]
            targets = entry.get("targets", [k])
            forcings = v if isinstance(v, (tuple, list)) else (v,)
            for target, forcing in zip(targets, forcings):
                registered_forcings.append(
                    (target, forcing, entry.get("attachment_style"), entry.get("timing"))
                )
        t_span = combo.get("t_span", self.spec.t_span)
        y0 = list(combo["y0"]) if "y0" in combo else self.spec.y0
        method = combo.get("method", self.spec.method)
        return model_kwargs, t_span, y0, method, registered_forcings

    def _store_run_result(self, run_id, status, output, error):
        mask = self.catalog["run_id"] == run_id
        if status == "done":
            self._results[run_id] = output
            self.catalog.loc[mask, "status"] = "done"
        else:
            self._results.pop(run_id, None)
            self.catalog.loc[mask, "status"] = "error"
            self.catalog.loc[mask, "error"] = error

    def submit(self, ids_or_df=None, rerun: bool = False, n_jobs: int = 1) -> "Sweep":
        """Run any requested combination not already stored.

        Parameters
        ----------
        ids_or_df : pandas.DataFrame, list of str, str, or None
            Which combinations to run -- a (typically filtered) view of
            `catalog`, a list of ``run_id``s, a single ``run_id``, or
            ``None`` for every combination.
        rerun : bool, default False
            If True, recompute the given ids even if already stored. Never
            drops results for ids not included in this call -- the results
            store only ever grows.
        n_jobs : int, default 1
            Number of worker processes. 1 (the default) runs sequentially
            in-process, unchanged from before. Any other value (e.g. -1 for
            all cores) runs combinations concurrently via
            ``joblib.Parallel``'s ``loky`` backend, which ships work to
            worker processes with `cloudpickle` rather than plain pickle --
            needed because a combination's kwargs may carry a `Forcing`
            built from a `ForcingSequence`, which plain pickle can't
            serialize (see `_run_one`).

        Returns
        -------
        Sweep
            ``self``, for chaining.
        """
        pending = []
        for run_id in self._normalize_ids(ids_or_df):
            if run_id not in self._combos:
                raise KeyError(f"Unknown run_id {run_id!r} -- not in this Sweep's catalog.")
            if run_id in self._results and not rerun:
                continue
            pending.append(run_id)

        if not pending:
            return self

        if n_jobs == 1:
            for run_id in pending:
                model_kwargs, t_span, y0, method, registered_forcings = self._run_args(run_id)
                status, output, error = _run_one(
                    self.spec.model_cls, model_kwargs, t_span, y0, method,
                    self.spec.solver_kwargs or None, registered_forcings,
                )
                self._store_run_result(run_id, status, output, error)
        else:
            all_args = [self._run_args(run_id) for run_id in pending]
            outcomes = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_run_one)(
                    self.spec.model_cls, model_kwargs, t_span, y0, method,
                    self.spec.solver_kwargs or None, registered_forcings,
                )
                for model_kwargs, t_span, y0, method, registered_forcings in all_args
            )
            for run_id, (status, output, error) in zip(pending, outcomes):
                self._store_run_result(run_id, status, output, error)
        return self

    def get(self, ids_or_df=None) -> dict:
        """Return stored results for the requested combinations.

        Parameters
        ----------
        ids_or_df : pandas.DataFrame, list of str, str, or None
            Same accepted forms as `submit`. ``None`` means every combination.

        Returns
        -------
        dict
            ``{run_id: Output}``, silently omitting anything pending, errored,
            or never submitted.
        """
        return {
            run_id: self._results[run_id]
            for run_id in self._normalize_ids(ids_or_df)
            if run_id in self._results
        }

    def filter(self, ids_or_df) -> "Sweep":
        """Return a new `Sweep` holding only the requested combinations.

        Both the catalog and the results store are independently copied --
        ``self`` is left untouched. This is the supported way to discard
        undesired combinations before running, or corrupted output after
        running, without losing the original.
        """
        ids = set(self._normalize_ids(ids_or_df))
        new = Sweep.__new__(Sweep)
        new.spec = self.spec
        new._axes = self._axes
        new._combos = {k: v for k, v in self._combos.items() if k in ids}
        new._results = dict({k: v for k, v in self._results.items() if k in ids})
        new.catalog = self.catalog[self.catalog["run_id"].isin(ids)].reset_index(drop=True).copy()
        return new

    # ------------------------------------------------------------------ #
    # persistence
    # ------------------------------------------------------------------ #
    def save_results(self, path, drop_dense_solution: bool = False) -> None:
        """Pickle this sweep's results store (``run_id -> Output``) to disk.

        Only the results store is saved -- never ``spec`` or ``catalog``.
        A `Forcing` built from a `ForcingSequence` (e.g. via
        `Forcing.from_sequence`) closes over a locally-defined function to
        evaluate itself, which plain pickle cannot serialize; `SweepSpec`
        and the catalog can hold such `Forcing` instances, so they are never
        included here. `Output` objects hold no such closures and pickle
        cleanly. Rebuild the `Sweep` from the same `SweepSpec` (cheap and
        deterministic -- it re-runs no integrations) and call `load_results`
        to restore previously computed results into it.

        Parameters
        ----------
        drop_dense_solution : bool, default False
            If True, each `Output`'s ``solution`` (the raw solver return,
            kept around for `Output.reframe_time_axis`'s dense-output path)
            is dropped before pickling -- it alone can be an order of
            magnitude larger than everything else in an `Output` combined
            (the dense interpolant stores per-step polynomial coefficients),
            for a capability most callers never use. The in-memory results
            store is untouched either way; this only affects what gets
            written to ``path``. A reloaded `Output` still has correct
            ``time``/``state_variables``/``diagnostic_variables``, just no
            dense-output resampling.
        """
        to_dump = self._results
        if drop_dense_solution:
            to_dump = {}
            for run_id, output in self._results.items():
                trimmed = copy.copy(output)
                trimmed.solution = None
                to_dump[run_id] = trimmed
        with open(path, "wb") as fh:
            pickle.dump(to_dump, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def load_results(self, path) -> "Sweep":
        """Load results previously saved with `save_results` into this Sweep.

        Only ``run_id``s that exist in this Sweep's own catalog are
        accepted; anything else is silently skipped, so loading results
        saved under a different `SweepSpec` (different axis values) can't
        contaminate this Sweep with stale or mismatched results.

        Returns
        -------
        Sweep
            ``self``, for chaining.
        """
        with open(path, "rb") as fh:
            loaded = pickle.load(fh)
        for run_id, output in loaded.items():
            if run_id in self._combos:
                self._results[run_id] = output
                self.catalog.loc[self.catalog["run_id"] == run_id, "status"] = "done"
        return self

    def __len__(self):
        return len(self._combos)

    def __repr__(self):
        done = sum(1 for s in self.catalog["status"] if s == "done")
        return f"Sweep({len(self)} combos, {done} done, axes={list(self._axes)})"


def extract_metrics(sweep: Sweep, metric_fn, ids_or_df=None) -> pd.DataFrame:
    """Compute per-run scalar metrics and left-join them onto a copy of ``sweep.catalog``.

    A standalone function, not a `Sweep` method -- it reads `sweep.get()` and
    `sweep.catalog` but never mutates either, keeping the enriched table a new
    object rather than a stored-catalog mutation (consistent with how
    `Sweep.filter` already works). A caller who wants the metrics to stick --
    e.g. so a plotting tool can use one as a hue column -- reassigns
    ``sweep.catalog`` to the returned frame explicitly.

    Parameters
    ----------
    sweep : Sweep
    metric_fn : callable
        ``Output -> dict`` of metric name -> scalar value, called once per
        stored result.
    ids_or_df : pandas.DataFrame, list of str, str, or None
        Which combinations to compute metrics for -- same accepted forms as
        `Sweep.submit`/`Sweep.get`. ``None`` (default) means every combination
        that has a stored result.

    Returns
    -------
    pandas.DataFrame
        A copy of ``sweep.catalog`` with one new column per key `metric_fn`
        returns, populated only for rows with a stored result -- anything
        pending, errored, or not requested is left as ``NaN``.
    """
    results = sweep.get(ids_or_df)
    if not results:
        return sweep.catalog.copy()
    rows = [{"run_id": run_id, **metric_fn(output)} for run_id, output in results.items()]
    return sweep.catalog.merge(pd.DataFrame(rows), on="run_id", how="left")
