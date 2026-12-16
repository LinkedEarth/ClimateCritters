"""Tests for climatecritters.utils.sweep.

Organised in tiers:

1. Classification -- parameter / forcing / configuration / run-config axes,
   against the real `Stommel` model (bistable regime, lambda_T >> lambda_S,
   shared with test_utils_bifurcation.py) plus a synthetic configuration-only
   fixture (no real model_critter has a constructor kwarg that ISN'T also
   mirrored into param_values, so that branch needs a purpose-built model).
2. Catalog -- stable, content-derived run_id; forcing axes display labels,
   not Forcing reprs.
3. Execution -- submit()/get() monotonic-store and rerun semantics; swept
   run-config (y0/t_span/method) values actually threaded through to
   Model.integrate().
4. filter() -- non-destructive, independent copies.
5. Validation errors -- unknown key, missing/duplicate forcing labels,
   reserved run-config key collision.
6. Persistence -- save_results()/load_results() round-trip, including a
   ForcingSequence-compiled forcing axis (the case plain pickle of the whole
   Sweep can't handle, since that `Forcing`'s eval closes over a locally
   defined function); unknown run_ids are ignored on load.
7. Metric extraction -- extract_metrics() left-joins computed columns onto a
   catalog copy without mutating the Sweep; NaN for unrequested/missing ids.
8. forcing_spec -- a Forcing-valued axis routed through register_forcing() by
   naming its key in SweepSpec.forcing_spec, rather than a constructor keyword:
   state-variable additive noise, parameter additive composition, the
   state-variable-without-an-entry error, forcing_spec/sweep key mismatches,
   unknown attachment_style/timing sub-keys, distinct-label validation,
   leaving a key out keeps the pre-existing constructor-kwarg behavior, and
   the parallel (n_jobs) execution path.
9. forcing_spec targets -- tuple-valued axes (correlated forcings for several
   targets from one combo, zipped against an explicit 'targets' list rather
   than crossed as independent axes): registers each target, matches manual
   register_forcing() calls, the no-forcing_spec/missing-targets/length-
   mismatch errors, and combined-label distinctness.
10. direct construction -- Sweep(model_cls, sweep=..., t_span=..., y0=...)
    builds the same SweepSpec internally as constructing one by hand, with
    model_cls positional-or-keyword; spec=/positional-SweepSpec still works;
    mixing the two forms, or giving neither, raises.
"""
import pickle

import numpy as np
import pytest

from climatecritters.core.forcing import Forcing, Hold, Ramp
from climatecritters.core.model import Model
from climatecritters.model_critters.stommel import Stommel
from climatecritters.utils.sweep import Sweep, SweepSpec, extract_metrics

BISTABLE_KWARGS = {"lambda_T": 5.0, "lambda_S": 0.2}


class _DummyModel(Model):
    """Fixture only -- exercises the configuration-only classification branch.

    `mode` is a constructor-only kwarg deliberately NOT mirrored into
    param_values (every real model_critter mirrors all of its ctor kwargs).
    """

    def __init__(self, var_name="dummy", alpha=1.0, mode="A", **kwargs):
        super().__init__(var_name, state_variables=["x"], **kwargs)
        self.alpha = alpha
        self.mode = mode
        self.param_values = {"alpha": alpha}

    def dydt(self, t, x):
        sign = 1.0 if self.mode == "A" else -1.0
        return [sign * self.get_param_value("alpha", t, x) * x[0]]


class TestClassification:
    def test_parameter_forcing_and_ambiguous_key(self):
        e_low = Forcing(lambda t: 0.1, label="E_low")
        e_high = Forcing(lambda t: 0.4, label="E_high")
        spec = SweepSpec(
            model_cls=Stommel,
            sweep={
                "alpha": [0.8, 1.0, 1.2],  # parameter axis
                "lambda_T": [1.0, 5.0],    # ambiguous -> parameter
                "E": [e_low, e_high],      # forcing axis
            },
            t_span=(0, 40), y0=[1.0, 0.0],
            base_kwargs={"lambda_S": 0.2},
        )
        sweep = Sweep(spec)
        assert sweep._axes["alpha"][0] == "parameter"
        assert sweep._axes["lambda_T"][0] == "parameter"
        assert sweep._axes["E"][0] == "forcing"
        assert len(sweep) == 3 * 2 * 2
        assert set(sweep.catalog["E"]) == {"E_low", "E_high"}

    def test_configuration_only_axis(self):
        spec = SweepSpec(
            model_cls=_DummyModel,
            sweep={"alpha": [0.1, 0.2], "mode": ["A", "B"]},
            t_span=(0, 5), y0=[1.0],
        )
        sweep = Sweep(spec)
        assert sweep._axes["alpha"][0] == "parameter"
        assert sweep._axes["mode"][0] == "configuration"
        assert len(sweep) == 4

    def test_swept_y0_and_t_span_and_method_are_run_config_axes(self):
        spec = SweepSpec(
            model_cls=Stommel,
            sweep={"E": [0.2, 0.3]},
            t_span=[(0, 10), (0, 20)],
            y0=[[1.0, -0.2], [1.0, 0.0], [1.0, 0.5]],
            method=["RK45", "LSODA"],
            base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert sweep._axes["y0"][0] == "run_config"
        assert sweep._axes["t_span"][0] == "run_config"
        assert sweep._axes["method"][0] == "run_config"
        assert len(sweep) == 2 * 3 * 2 * 2

    def test_fixed_y0_t_span_method_are_not_axes(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            t_span=(0, 40), y0=[1.0, 0.0], method="RK45",
            base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert set(sweep._axes) == {"E"}


class TestCatalog:
    def test_run_id_is_content_derived_not_row_index(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 40), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        full = Sweep(spec)
        reversed_spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.3, 0.25, 0.2]},
            t_span=(0, 40), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        reversed_sweep = Sweep(reversed_spec)
        id_by_e_full = dict(zip(full.catalog["E"], full.catalog["run_id"]))
        id_by_e_rev = dict(zip(reversed_sweep.catalog["E"], reversed_sweep.catalog["run_id"]))
        assert id_by_e_full == id_by_e_rev

    def test_catalog_shows_forcing_label_not_repr(self):
        f = Forcing(lambda t: 0.2, label="steady")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [f]},
            t_span=(0, 40), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert list(sweep.catalog["E"]) == ["steady"]

    def test_never_holds_output_objects(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit()
        assert "output" not in sweep.catalog.columns
        assert all(sweep.catalog["status"] == "done")


class TestExecution:
    def test_submit_and_get_are_monotonic(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        subset = list(sweep.catalog["run_id"])[:2]

        sweep.submit(subset)
        assert set(sweep.get()) == set(subset)

        call_count = {"n": 0}
        original_integrate = Stommel.integrate

        def counting_integrate(self, *args, **kwargs):
            call_count["n"] += 1
            return original_integrate(self, *args, **kwargs)

        Stommel.integrate = counting_integrate
        try:
            sweep.submit(subset)  # rerun=False -> no-op
            assert call_count["n"] == 0
            sweep.submit(subset, rerun=True)
            assert call_count["n"] == len(subset)
        finally:
            Stommel.integrate = original_integrate

        sweep.submit()
        assert len(sweep.get()) == len(sweep)

    def test_submit_n_jobs_parallel_matches_sequential(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3, 0.35]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
            solver_kwargs={"rtol": 1e-8, "atol": 1e-10},
        )
        sequential = Sweep(spec)
        sequential.submit()
        parallel = Sweep(spec)
        parallel.submit(n_jobs=2)

        assert set(parallel.get()) == set(sequential.get())
        assert all(parallel.catalog["status"] == "done")
        for run_id, output in sequential.get().items():
            np.testing.assert_allclose(
                output.diagnostic_variables["q"],
                parallel.get()[run_id].diagnostic_variables["q"],
            )

    def test_submit_n_jobs_parallel_handles_forcing_axis(self):
        # Forcing.from_sequence closes over a locally defined function (see
        # TestPersistence._sequence_forcing_spec) -- plain multiprocessing
        # pickling would choke shipping this to a worker. loky ships work
        # with cloudpickle instead, which handles it.
        ramps = [
            Forcing.from_sequence(
                [Hold(duration=1.0, value=0.2), Ramp(duration=d, y0=0.2, yf=0.35)],
                label=f"ramp_{d}",
            )
            for d in (2.0, 5.0, 8.0)
        ]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": ramps},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit(n_jobs=2)
        assert len(sweep.get()) == len(sweep)
        assert all(sweep.catalog["status"] == "done")

    def test_submit_n_jobs_parallel_isolates_errors(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], method=["RK45", "NOT_A_METHOD"],
            base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit(n_jobs=2)

        statuses = set(sweep.catalog["status"])
        assert statuses == {"done", "error"}
        good_ids = sweep.catalog.loc[sweep.catalog["status"] == "done", "run_id"]
        bad_ids = sweep.catalog.loc[sweep.catalog["status"] == "error", "run_id"]
        assert set(sweep.get()) == set(good_ids)
        assert all(sweep.catalog.loc[sweep.catalog["run_id"].isin(bad_ids), "error"].notna())

    def test_get_omits_not_yet_done(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert sweep.get() == {}

    def test_swept_y0_is_threaded_through_to_integrate(self):
        ic_values = [-0.2, 0.0, 0.5]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            t_span=(0, 10), y0=[[1.0, ic] for ic in ic_values],
            base_kwargs=BISTABLE_KWARGS,
            solver_kwargs={"rtol": 1e-8, "atol": 1e-10},
        )
        sweep = Sweep(spec)
        sweep.submit()
        results = sweep.get()
        assert len(results) == len(sweep)
        for run_id, output in results.items():
            row = sweep.catalog.loc[sweep.catalog["run_id"] == run_id].iloc[0]
            assert output.state_variables["T"][0] == pytest.approx(row["y0"][0])
            assert output.state_variables["S"][0] == pytest.approx(row["y0"][1])


class TestFilter:
    def test_filter_is_non_destructive(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit()
        good_ids = list(sweep.catalog["run_id"])[:-1]

        cleaned = sweep.filter(good_ids)
        assert len(cleaned) == len(good_ids)
        assert len(sweep) == 3
        assert len(sweep.get()) == 3
        assert cleaned._results is not sweep._results
        assert cleaned.catalog is not sweep.catalog

    def test_filter_before_submit_keeps_pending(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        candidate = sweep.filter(sweep.catalog[sweep.catalog["E"] == 0.2])
        assert len(candidate) == 1
        assert all(candidate.catalog["status"] == "pending")


class TestPersistence:
    def _sequence_forcing_spec(self):
        # A ForcingSequence-compiled Forcing's eval closes over a locally
        # defined function (Forcing._from_compiled's `_forcing_func`), which
        # plain pickle cannot serialize -- the reason save_results() only
        # ever pickles the results store, never `spec` or `catalog`.
        ramps = [
            Forcing.from_sequence(
                [Hold(duration=1.0, value=0.2), Ramp(duration=d, y0=0.2, yf=0.35)],
                label=f"ramp_{d}",
            )
            for d in (2.0, 5.0)
        ]
        # Exact exception class is a pickle-implementation detail that varies
        # across Python versions (e.g. a bare AttributeError on 3.12/3.13 vs.
        # PicklingError on 3.14) -- both confirm the same non-picklability.
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(ramps[0])
        return SweepSpec(
            model_cls=Stommel, sweep={"E": ramps},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )

    def test_save_and_load_results_roundtrip(self, tmp_path):
        spec = self._sequence_forcing_spec()
        sweep = Sweep(spec)
        sweep.submit()
        path = tmp_path / "results.pkl"
        sweep.save_results(path)

        reloaded = Sweep(spec)  # fresh Sweep, same spec, nothing submitted
        assert reloaded.get() == {}
        reloaded.load_results(path)

        assert set(reloaded.get()) == set(sweep.get())
        assert all(reloaded.catalog["status"] == "done")
        for run_id, output in sweep.get().items():
            np.testing.assert_array_equal(
                output.diagnostic_variables["q"],
                reloaded.get()[run_id].diagnostic_variables["q"],
            )

    def test_load_results_ignores_unknown_run_ids(self, tmp_path):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit()
        path = tmp_path / "results.pkl"
        sweep.save_results(path)

        narrower_spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        narrower = Sweep(narrower_spec)
        narrower.load_results(path)

        assert len(narrower.get()) == 2
        assert set(narrower.get()) == set(narrower.catalog["run_id"])

    def test_save_results_drop_dense_solution_shrinks_file_and_keeps_data(self, tmp_path):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit()
        assert all(output.solution is not None for output in sweep.get().values())

        full_path = tmp_path / "full.pkl"
        trimmed_path = tmp_path / "trimmed.pkl"
        sweep.save_results(full_path)
        sweep.save_results(trimmed_path, drop_dense_solution=True)

        assert trimmed_path.stat().st_size < full_path.stat().st_size
        # save_results must not mutate the live, in-memory results store.
        assert all(output.solution is not None for output in sweep.get().values())

        reloaded = Sweep(spec)
        reloaded.load_results(trimmed_path)
        assert all(output.solution is None for output in reloaded.get().values())
        for run_id, output in sweep.get().items():
            np.testing.assert_array_equal(
                output.diagnostic_variables["q"],
                reloaded.get()[run_id].diagnostic_variables["q"],
            )


class TestMetricExtraction:
    def _spec(self):
        return SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.25, 0.3]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )

    def test_joins_metric_columns_without_mutating_sweep(self):
        sweep = Sweep(self._spec())
        sweep.submit()
        original_catalog = sweep.catalog.copy()

        enriched = extract_metrics(sweep, lambda output: {"q_final": output.diagnostic_variables["q"][-1]})

        assert "q_final" in enriched.columns
        assert "q_final" not in sweep.catalog.columns
        assert sweep.catalog.equals(original_catalog)
        for run_id, output in sweep.get().items():
            row = enriched.loc[enriched["run_id"] == run_id].iloc[0]
            assert row["q_final"] == output.diagnostic_variables["q"][-1]

    def test_multiple_metric_keys(self):
        sweep = Sweep(self._spec())
        sweep.submit()

        def metric_fn(output):
            q = output.diagnostic_variables["q"]
            return {"q_final": q[-1], "branch": "on" if q[-1] > 0 else "off"}

        enriched = extract_metrics(sweep, metric_fn)
        assert set(enriched["branch"].unique()) <= {"on", "off"}
        assert len(enriched) == len(sweep.catalog)

    def test_unrequested_or_missing_rows_are_nan(self):
        sweep = Sweep(self._spec())
        ids = list(sweep.catalog["run_id"])
        sweep.submit(ids[:-1])  # leave the last combination un-submitted

        enriched = extract_metrics(sweep, lambda output: {"q_final": output.diagnostic_variables["q"][-1]})
        missing_row = enriched.loc[enriched["run_id"] == ids[-1]].iloc[0]
        assert np.isnan(missing_row["q_final"])

        subset_enriched = extract_metrics(sweep, lambda output: {"q_final": 0.0}, ids_or_df=ids[:1])
        assert subset_enriched.loc[subset_enriched["run_id"] == ids[1], "q_final"].isna().all()

    def test_no_stored_results_returns_catalog_copy(self):
        sweep = Sweep(self._spec())
        enriched = extract_metrics(sweep, lambda output: {"q_final": 0.0})
        assert list(enriched.columns) == list(sweep.catalog.columns)
        assert enriched is not sweep.catalog


class TestForcingSpecAttachment:
    """`SweepSpec.forcing_spec` -- routing a Forcing-valued axis through
    `register_forcing` by naming its key, rather than wrapping each value."""

    def test_state_additive_forcing_spec_changes_trajectory(self):
        eps0 = Forcing(lambda t: 0.0, label="eps0")
        eps1 = Forcing(lambda t: 0.05, label="eps1")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"S": [eps0, eps1]},
            forcing_spec={"S": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert set(sweep.catalog["S"]) == {"eps0", "eps1"}
        sweep.submit()
        assert all(sweep.catalog["status"] == "done")

        row0 = sweep.catalog.loc[sweep.catalog["S"] == "eps0", "run_id"].iloc[0]
        row1 = sweep.catalog.loc[sweep.catalog["S"] == "eps1", "run_id"].iloc[0]
        out0, out1 = sweep.get(row0)[row0], sweep.get(row1)[row1]
        # RK45 is adaptive -- the two runs' time grids need not even be the same
        # length, so compare final states rather than full arrays.
        assert not np.isclose(out0.state_variables["S"][-1], out1.state_variables["S"][-1])

    def test_parameter_additive_forcing_spec_matches_manual_register_forcing(self):
        pulse = Forcing(lambda t: 0.1, label="pulse")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [pulse]},
            forcing_spec={"E": {"attachment_style": "additive"}},  # timing omitted -> forced to "pre"
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs={**BISTABLE_KWARGS, "E": 0.0},
        )
        sweep = Sweep(spec)
        sweep.submit()
        run_id = sweep.catalog["run_id"].iloc[0]
        swept_output = sweep.get(run_id)[run_id]

        manual = Stommel(E=0.0, **BISTABLE_KWARGS)
        manual.register_forcing("E", pulse, attachment_style="additive")
        manual_output = manual.integrate(t_span=(0, 10), y0=[1.0, 0.0], method="RK45")

        np.testing.assert_array_equal(
            swept_output.diagnostic_variables["q"], manual_output.diagnostic_variables["q"]
        )

    def test_state_variable_without_forcing_spec_entry_raises_helpful_error(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"S": [Forcing(lambda t: 0.1, label="bad")]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="forcing_spec"):
            Sweep(spec)

    def test_forcing_spec_key_not_in_param_values_or_state_raises(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"not_a_real_target": [Forcing(lambda t: 0.0, label="x")]},
            forcing_spec={"not_a_real_target": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match=r"forcing_spec\['not_a_real_target'\]\['targets'\]"):
            Sweep(spec)

    def test_forcing_spec_key_without_matching_sweep_axis_raises(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [0.2, 0.3]},
            forcing_spec={"S": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="don't match any Forcing-valued"):
            Sweep(spec)

    def test_forcing_spec_unknown_subkey_raises(self):
        spec = SweepSpec(
            model_cls=Stommel, sweep={"S": [Forcing(lambda t: 0.1, label="x")]},
            forcing_spec={"S": {"attachment_stile": "additive", "timing": "pre"}},  # typo
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="unknown key"):
            Sweep(spec)

    def test_key_absent_from_forcing_spec_keeps_constructor_kwarg_behavior(self):
        # A Forcing-valued PARAMETER axis with no forcing_spec entry is completely
        # unaffected by this feature -- same "forcing" classification as before
        # RegisteredForcing/forcing_spec ever existed.
        ramp = Forcing(lambda t: 0.25, label="ramp")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"E": [ramp]},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert sweep._axes["E"][0] == "forcing"

    def test_distinct_labels_still_required_within_a_forcing_spec_axis(self):
        dup = Forcing(lambda t: 0.1, label="dup")
        other = Forcing(lambda t: 0.2, label="dup")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"S": [dup, other]},
            forcing_spec={"S": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="distinct"):
            Sweep(spec)

    def test_submit_n_jobs_parallel_applies_forcing_spec(self):
        eps0 = Forcing(lambda t: 0.0, label="eps0")
        eps1 = Forcing(lambda t: 0.05, label="eps1")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"S": [eps0, eps1]},
            forcing_spec={"S": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sequential = Sweep(spec)
        sequential.submit()
        parallel = Sweep(spec)
        parallel.submit(n_jobs=2)

        assert all(parallel.catalog["status"] == "done")
        for run_id, output in sequential.get().items():
            np.testing.assert_allclose(
                output.diagnostic_variables["q"], parallel.get()[run_id].diagnostic_variables["q"],
            )


class TestForcingSpecTargets:
    """Tuple-valued forcing axes -- correlated forcings for multiple targets
    from one combo (e.g. two noise signals derived from the same seed),
    zipped against an explicit forcing_spec['targets'] list rather than
    crossed as independent axes."""

    def test_tuple_axis_registers_each_target(self):
        pairs = [
            (Forcing(lambda t: 0.01, label="s0"), Forcing(lambda t: -0.01, label="t0")),
            (Forcing(lambda t: 0.05, label="s1"), Forcing(lambda t: -0.05, label="t1")),
        ]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": pairs},
            forcing_spec={"noise": {"targets": ("S", "T"), "attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        assert sweep._axes["noise"][0] == "registered_forcing"
        assert set(sweep.catalog["noise"]) == {"s0+t0", "s1+t1"}
        sweep.submit()
        assert all(sweep.catalog["status"] == "done")

        row0 = sweep.catalog.loc[sweep.catalog["noise"] == "s0+t0", "run_id"].iloc[0]
        row1 = sweep.catalog.loc[sweep.catalog["noise"] == "s1+t1", "run_id"].iloc[0]
        out0, out1 = sweep.get(row0)[row0], sweep.get(row1)[row1]
        assert not np.isclose(out0.state_variables["S"][-1], out1.state_variables["S"][-1])

    def test_tuple_axis_matches_manual_register_forcing_calls(self):
        s_forcing = Forcing(lambda t: 0.1, label="s")
        t_forcing = Forcing(lambda t: -0.1, label="t")
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": [(s_forcing, t_forcing)]},
            forcing_spec={"noise": {"targets": ("S", "T"), "attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)
        sweep.submit()
        run_id = sweep.catalog["run_id"].iloc[0]
        swept_output = sweep.get(run_id)[run_id]

        manual = Stommel(**BISTABLE_KWARGS)
        manual.register_forcing("S", s_forcing, attachment_style="additive", timing="pre")
        manual.register_forcing("T", t_forcing, attachment_style="additive", timing="pre")
        manual_output = manual.integrate(t_span=(0, 10), y0=[1.0, 0.0], method="RK45")

        np.testing.assert_array_equal(
            swept_output.diagnostic_variables["q"], manual_output.diagnostic_variables["q"]
        )

    def test_tuple_axis_without_forcing_spec_raises(self):
        pairs = [(Forcing(lambda t: 0.1, label="s"), Forcing(lambda t: -0.1, label="t"))]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": pairs},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="tuples of Forcing"):
            Sweep(spec)

    def test_tuple_axis_missing_targets_raises(self):
        pairs = [(Forcing(lambda t: 0.1, label="s"), Forcing(lambda t: -0.1, label="t"))]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": pairs},
            forcing_spec={"noise": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="'targets' is required"):
            Sweep(spec)

    def test_tuple_axis_targets_length_mismatch_raises(self):
        pairs = [(Forcing(lambda t: 0.1, label="s"), Forcing(lambda t: -0.1, label="t"))]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": pairs},
            forcing_spec={"noise": {"targets": ("S",), "attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        with pytest.raises(ValueError, match="must match"):
            Sweep(spec)

    def test_tuple_axis_combined_label_requires_distinctness(self):
        shared_s = Forcing(lambda t: 0.1, label="shared_s")
        pairs = [
            (shared_s, Forcing(lambda t: -0.1, label="t_a")),
            (shared_s, Forcing(lambda t: -0.2, label="t_b")),
        ]
        spec = SweepSpec(
            model_cls=Stommel, sweep={"noise": pairs},
            forcing_spec={"noise": {"targets": ("S", "T"), "attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS,
        )
        sweep = Sweep(spec)  # combined labels "shared_s+t_a" / "shared_s+t_b" are distinct -> fine
        assert len(sweep) == 2


class TestValidationErrors:
    def _spec(self, **overrides):
        kwargs = dict(
            model_cls=Stommel, sweep={}, t_span=(0, 1), y0=[1.0, 0.0],
            base_kwargs=BISTABLE_KWARGS,
        )
        kwargs.update(overrides)
        return SweepSpec(**kwargs)

    def test_unknown_key(self):
        with pytest.raises(ValueError, match="Unknown sweep key"):
            Sweep(self._spec(sweep={"not_a_real_key": [1, 2]}))

    def test_forcing_missing_label(self):
        with pytest.raises(ValueError, match="must have `label` set"):
            Sweep(self._spec(sweep={"E": [Forcing(lambda t: 0.1)]}))

    def test_forcing_duplicate_labels(self):
        f1 = Forcing(lambda t: 0.1, label="dup")
        f2 = Forcing(lambda t: 0.2, label="dup")
        with pytest.raises(ValueError, match="must be distinct"):
            Sweep(self._spec(sweep={"E": [f1, f2]}))

    def test_reserved_run_config_key_collision(self):
        with pytest.raises(ValueError, match="reserved SweepSpec run-config"):
            Sweep(self._spec(sweep={"y0": [1, 2]}))


class TestDirectConstruction:
    def _kwargs(self, **overrides):
        kwargs = dict(
            sweep={"lambda_T": [4.0, 5.0]},
            t_span=(0, 1),
            y0=[1.0, 0.0],
            base_kwargs={"lambda_S": 0.2},
        )
        kwargs.update(overrides)
        return kwargs

    def test_model_cls_keyword_matches_spec_construction(self):
        via_kwargs = Sweep(model_cls=Stommel, **self._kwargs())
        via_spec = Sweep(SweepSpec(model_cls=Stommel, **self._kwargs()))
        assert via_kwargs.catalog.drop(columns="run_id").equals(
            via_spec.catalog.drop(columns="run_id")
        )
        assert list(via_kwargs.catalog["run_id"]) == list(via_spec.catalog["run_id"])

    def test_model_cls_positional_matches_keyword(self):
        positional = Sweep(Stommel, **self._kwargs())
        keyword = Sweep(model_cls=Stommel, **self._kwargs())
        assert list(positional.catalog["run_id"]) == list(keyword.catalog["run_id"])

    def test_submit_and_get_work_without_a_spec(self):
        sweep = Sweep(Stommel, **self._kwargs())
        sweep.submit()
        assert len(sweep.get()) == 2

    def test_forcing_spec_kwarg_is_forwarded(self):
        noise = Forcing(lambda t: 0.01, label="noise")
        sweep = Sweep(
            Stommel,
            sweep={"S": [noise]},
            forcing_spec={"S": {"attachment_style": "additive", "timing": "pre"}},
            t_span=(0, 1),
            y0=[1.0, 0.0],
            base_kwargs=BISTABLE_KWARGS,
        )
        assert sweep._axes["S"][0] == "registered_forcing"

    def test_spec_positional_still_works(self):
        spec = SweepSpec(model_cls=Stommel, **self._kwargs())
        sweep = Sweep(spec)
        assert sweep.spec is spec

    def test_spec_keyword_still_works(self):
        spec = SweepSpec(model_cls=Stommel, **self._kwargs())
        sweep = Sweep(spec=spec)
        assert sweep.spec is spec

    def test_missing_required_kwarg_raises(self):
        with pytest.raises(TypeError, match="missing required keyword"):
            Sweep(Stommel, t_span=(0, 1), y0=[1.0, 0.0])

    def test_no_model_cls_and_no_spec_raises(self):
        with pytest.raises(TypeError, match="requires either a SweepSpec"):
            Sweep()

    def test_model_cls_positional_and_spec_keyword_raises(self):
        spec = SweepSpec(model_cls=Stommel, **self._kwargs())
        with pytest.raises(TypeError, match="model_cls positionally and spec="):
            Sweep(Stommel, spec=spec)

    def test_spec_positional_and_spec_keyword_raises(self):
        spec = SweepSpec(model_cls=Stommel, **self._kwargs())
        with pytest.raises(TypeError, match="SweepSpec positionally and spec="):
            Sweep(spec, spec=spec)
