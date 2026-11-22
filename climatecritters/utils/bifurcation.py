"""Lightweight equilibrium continuation and local stability analysis.

This is not a general-purpose continuation package (no pseudo-arclength, no
branch switching at bifurcation points) -- it is a thin layer on top of
``scipy.optimize.fsolve`` and a finite-difference Jacobian, built to work on
any ``Model`` subclass without per-model code. It relies on two things every
``Model`` already provides: ``dydt(t, y)`` and ``set_param_value(name,
value)``.

Equilibria are found by Newton-solving ``model.dydt(t, y) == 0`` with one
named parameter held at a literal constant (bypassing any registered
``Forcing``, which is the right convention for bifurcation analysis: the
parameter is quasi-statically frozen, not time-varying). A branch is traced
by natural-parameter continuation: step the parameter, warm-start Newton from
the previous equilibrium, and classify local stability from the eigenvalues
of the finite-difference Jacobian. A branch terminates -- marking a
fold/turning point -- wherever Newton fails to converge or jumps to a
solution far from the previous point (natural-parameter continuation cannot
follow a branch past a vertical tangent).

This assumes ``dydt(t, y)`` is a pure function of the (integrated) state --
true for most ``model_critters``, but not for the handful (e.g. ``G24``) whose
dynamics include a discrete, history-dependent switch stored outside the
integrated state vector (``non_integrated_state_vars``). ``find_equilibrium``
raises ``ValueError`` immediately for those models rather than silently
returning a meaningless root.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from scipy.optimize import fsolve


def numerical_jacobian(f, y, eps=1e-6):
    """Finite-difference Jacobian of a vector-valued function at a point.

    Parameters
    ----------
    f : callable
        Function with signature ``f(y) -> array-like`` of the same length as
        ``y``.
    y : array-like
        Point at which to evaluate the Jacobian.
    eps : float
        Relative finite-difference step size. Default ``1e-6``.

    Returns
    -------
    J : ndarray, shape (n, n)
        ``J[i, j] = d f_i / d y_j``, evaluated by forward differences.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    f0 = np.asarray(f(y), dtype=float)
    J = np.zeros((n, n))
    for j in range(n):
        step = eps * max(1.0, abs(y[j]))
        dy = np.zeros(n)
        dy[j] = step
        f1 = np.asarray(f(y + dy), dtype=float)
        J[:, j] = (f1 - f0) / step
    return J


def classify_stability(J, tol=1e-8):
    """Classify local stability from the eigenvalues of a Jacobian.

    Parameters
    ----------
    J : array-like, shape (n, n)
        Jacobian at an equilibrium.
    tol : float
        Eigenvalues with real part within ``tol`` of zero are treated as
        marginal (bifurcation point) rather than definitively stable or
        unstable. Default ``1e-8``.

    Returns
    -------
    label : {'stable', 'unstable', 'marginal'}
        ``'stable'`` if every eigenvalue has negative real part, ``'marginal'``
        if any eigenvalue's real part is within ``tol`` of zero (a fold
        signature if the eigenvalue is real, a Hopf signature if it is part of
        a complex-conjugate pair), otherwise ``'unstable'``.
    eigvals : ndarray
        Eigenvalues of ``J``, for inspection (e.g. to tell a fold from a Hopf
        crossing).
    """
    eigvals = np.linalg.eigvals(np.asarray(J, dtype=float))
    real_parts = eigvals.real
    if np.any(np.abs(real_parts) < tol):
        return 'marginal', eigvals
    if np.all(real_parts < 0):
        return 'stable', eigvals
    return 'unstable', eigvals


@contextmanager
def _frozen_param(model, param_name, value):
    """Temporarily set ``param_name`` to a literal constant, then restore it."""
    original = model.param_values.get(param_name, None)
    model.set_param_value(param_name, float(value))
    try:
        yield
    finally:
        if original is not None:
            model.set_param_value(param_name, original)


def _prime_bookkeeping(model, y0):
    """Initialize the per-run bookkeeping some ``dydt`` implementations mutate.

    A handful of models (e.g. ``Lorenz63``, ``G24``, ``EBM0D``) accumulate
    ``self.state_variables`` / ``self.time`` as a side effect inside ``dydt``
    itself, rather than via ``uses_post_history``. That pattern assumes
    ``Model.integrate()`` has already run its setup (see ``integrate()``,
    which builds these same arrays before starting the solver loop) --
    calling ``dydt`` directly otherwise crashes on the first append. This
    reproduces that minimal setup so ``dydt`` can be evaluated standalone. It
    is a no-op in effect for models whose ``dydt`` has no such side effect,
    at the cost of harmlessly overwriting ``state_variables``/``time`` (only
    used here, never meant to be read back by the caller).

    Assumes every declared state variable is integrated; ``find_equilibrium``
    checks and raises before this would be called otherwise, so this is not
    re-checked here.
    """
    y0 = np.asarray(y0, dtype=float)
    if model.state_variables_names:
        dtype = [(var, float) for var in model.state_variables_names]
        model.state_variables = np.array([tuple(y0)], dtype=dtype)
    else:
        dtype = [type(val) for val in y0]
        model.state_variables = np.array(y0, dtype=dtype)
    model.dtypes = dtype
    model.time = [0.0]


def find_equilibrium(model, param_name, param_value, y0_guess, t=0.0, full_output=False):
    """Newton-solve ``model.dydt(t, y) == 0`` with one parameter held fixed.

    Parameters
    ----------
    model : climatecritters.core.model.Model
        Any model instance. Its integrated state variables define the
        dimension of the root-finding problem.
    param_name : str
        Name of the parameter to hold fixed at ``param_value`` for this
        solve (must be a key in ``model.param_values``).
    param_value : float
        The value to hold ``param_name`` at.
    y0_guess : array-like
        Initial guess for the equilibrium state, length
        ``len(model.integrated_state_vars)``.
    t : float
        Time at which to evaluate ``dydt``. Only matters if the model's
        *other* parameters are explicitly time-dependent; irrelevant for a
        fully autonomous model. Default ``0.0``.
    full_output : bool
        If ``True``, also return the raw ``scipy.optimize.fsolve`` diagnostic
        output. Default ``False``.

    Returns
    -------
    y_eq : ndarray
        The equilibrium state (meaningful only if ``converged`` is ``True``).
    converged : bool
        Whether ``fsolve`` reported convergence.
    info, msg : optional
        Only returned if ``full_output=True``: the ``fsolve`` diagnostic
        dict and message string.

    Notes
    -----
    This evaluates ``model.dydt`` directly, not the forcing-wrapped version
    used internally by ``integrate()``. Any ``Forcing`` registered on
    ``param_name`` is therefore ignored for the duration of this call --
    intentional, since a bifurcation parameter is being treated as frozen,
    not time-varying. ``param_name``'s value on ``model`` is restored to
    whatever it was before the call once this function returns.
    """
    if model.non_integrated_state_vars:
        raise ValueError(
            f"{type(model).__name__} has non-integrated state variable(s) "
            f"{model.non_integrated_state_vars!r}. This module assumes dydt(t, y) is a "
            "pure function of the integrated state; models with a discrete/history-dependent "
            "state (e.g. a hybrid switch) are not supported."
        )
    y0_guess = np.asarray(y0_guess, dtype=float)
    _prime_bookkeeping(model, y0_guess)
    with _frozen_param(model, param_name, param_value):
        def residual(y):
            return np.asarray(model.dydt(t, y), dtype=float)

        y_eq, info, ier, msg = fsolve(residual, y0_guess, full_output=True)

    converged = (ier == 1)
    if full_output:
        return y_eq, converged, info, msg
    return y_eq, converged


class Branch:
    """A traced equilibrium branch: a parameter array with matching equilibria.

    Constructed by :func:`continuation_curve`; not usually built directly.

    Attributes
    ----------
    param_name : str
        Name of the parameter that was swept.
    label : str or None
        Caller-supplied label (e.g. ``'thermal branch'``) for plotting/bookkeeping.
    """

    def __init__(self, records, param_name, label=None):
        self._records = records
        self.param_name = param_name
        self.label = label

    @property
    def params(self):
        """Swept parameter values along the branch, in trace order."""
        return np.array([r['param'] for r in self._records])

    @property
    def states(self):
        """Equilibrium states along the branch, shape (n_points, n_state_vars)."""
        return np.array([r['y'] for r in self._records])

    @property
    def stability(self):
        """Per-point stability labels ('stable' / 'unstable' / 'marginal')."""
        return [r['stability'] for r in self._records]

    @property
    def eigvals(self):
        """Per-point Jacobian eigenvalues."""
        return [r['eigvals'] for r in self._records]

    def state(self, index_or_name):
        """Return one state-variable's values along the branch.

        Parameters
        ----------
        index_or_name : int or str
            Column index, or a name from ``model.state_variables_names``
            (requires the branch to have been built with ``var_names``).
        """
        if isinstance(index_or_name, str):
            if self._var_names is None or index_or_name not in self._var_names:
                raise KeyError(f"No state variable named '{index_or_name}' on this branch.")
            index_or_name = self._var_names.index(index_or_name)
        return self.states[:, index_or_name]

    @property
    def fold_param(self):
        """Parameter value at the end of the branch (``None`` if the branch is empty).

        If the branch terminated early (see :func:`continuation_curve`), this
        is the last parameter value for which an equilibrium was found --
        i.e. an estimate of the fold/turning point, accurate to the step
        size used.
        """
        return self.params[-1] if self._records else None

    _var_names = None

    def __len__(self):
        return len(self._records)

    def __repr__(self):
        n = len(self._records)
        rng = (self.params[0], self.params[-1]) if n else (None, None)
        return f"Branch(label={self.label!r}, n={n}, {self.param_name} in {rng})"


def continuation_curve(model, param_name, param_values, y0_guess, t=0.0,
                       residual_tol=1e-6, max_jump=None, label=None):
    """Trace an equilibrium branch by natural-parameter continuation.

    Steps ``param_name`` through ``param_values`` in order, Newton-correcting
    the equilibrium at each step from a warm start at the previous point's
    solution. Stops as soon as a step fails to produce a nearby, converged
    equilibrium -- this is the lightweight stand-in for fold detection: true
    pseudo-arclength continuation can step past a vertical tangent, natural
    continuation (stepping the parameter and solving for the state) cannot,
    so where it stops is where the branch folds.

    Parameters
    ----------
    model : climatecritters.core.model.Model
        Model to analyze.
    param_name : str
        Parameter to sweep.
    param_values : array-like
        Ordered sequence of parameter values to step through. The first
        value is solved from ``y0_guess``; every later value is solved from
        the previous step's converged equilibrium.
    y0_guess : array-like
        Initial guess for the equilibrium at ``param_values[0]``.
    t : float
        Time passed to ``dydt`` at every step. Default ``0.0``.
    residual_tol : float
        An accepted equilibrium whose residual norm (relative to the state's
        own norm) exceeds this is treated as a failed step. Default ``1e-6``.
    max_jump : float or None
        An accepted equilibrium whose distance from the previous point
        exceeds this is treated as a failed step (natural continuation
        jumping to an unrelated branch rather than following this one). If
        ``None`` (default), a heuristic of ``10x`` the median step-to-step
        displacement seen so far is used once at least 3 points have been
        traced; no jump check is applied before that.
    label : str, optional
        Stored on the returned :class:`Branch` for bookkeeping/plotting.

    Returns
    -------
    branch : Branch
        The traced branch, possibly shorter than ``param_values`` if a fold
        (or other Newton failure) was hit partway through.
    """
    param_values = np.asarray(param_values, dtype=float)
    y_guess = np.asarray(y0_guess, dtype=float).copy()

    records = []
    jumps = []
    for p in param_values:
        y_eq, converged = find_equilibrium(model, param_name, p, y_guess, t=t)
        if not converged:
            break

        if records:
            jump = float(np.linalg.norm(y_eq - records[-1]['y']))
            jump_limit = max_jump
            if jump_limit is None and len(jumps) >= 2:
                jump_limit = 10.0 * float(np.median(jumps))
            if jump_limit is not None and jump > jump_limit:
                break
            jumps.append(jump)

        with _frozen_param(model, param_name, p):
            resid = np.asarray(model.dydt(t, y_eq), dtype=float)
        if np.linalg.norm(resid) > residual_tol * max(1.0, np.linalg.norm(y_eq)):
            break

        with _frozen_param(model, param_name, p):
            J = numerical_jacobian(lambda y: np.asarray(model.dydt(t, y), dtype=float), y_eq)
        stability, eigvals = classify_stability(J)

        records.append({'param': float(p), 'y': y_eq.copy(), 'stability': stability, 'eigvals': eigvals})
        y_guess = y_eq

    branch = Branch(records, param_name=param_name, label=label)
    branch._var_names = list(model.state_variables_names) or None
    return branch
