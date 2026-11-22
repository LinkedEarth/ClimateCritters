"""Tests for climatecritters.utils.bifurcation.

Organised in three tiers:

1. Unit -- numerical_jacobian / classify_stability against hand-built,
   analytically-known inputs.
2. Model cross-checks -- continuation_curve / find_equilibrium against
   independently-known results for real model_critters:
   - Stommel: a hand-verified bistable (lambda_T >> lambda_S) parameter set,
     known numerically to fold near E=0.201 and E=0.319.
   - Melcher25: the model's own hand-derived analytic thresholds
     (compute_stability_thresholds), which should match the numeric
     Hopf/fold points found by continuation.
   - Lorenz63: the textbook pitchfork (rho=1) and Hopf
     (rho = sigma*(sigma+beta+3)/(sigma-beta-1)) locations. This is also a
     regression test for the dydt-side-effect bug (Lorenz63.dydt mutates
     self.state_variables, which crashes unless bookkeeping is primed first).
3. Unsupported models -- a model with a non-integrated (discrete/hybrid)
   state variable must raise a clear error rather than silently returning a
   meaningless root.
"""

import numpy as np
import pytest

from climatecritters.model_critters.g24 import Model3
from climatecritters.model_critters.lorenz import Lorenz63
from climatecritters.model_critters.melcher25 import Melcher25
from climatecritters.model_critters.stommel import Stommel
from climatecritters.utils.bifurcation import (
    classify_stability,
    continuation_curve,
    find_equilibrium,
    numerical_jacobian,
)


class TestNumericalJacobian:
    def test_matches_analytic_jacobian(self):
        # f(y) = [y0**2 + y1, y0 * y1]  ->  J = [[2*y0, 1], [y1, y0]]
        def f(y):
            return np.array([y[0] ** 2 + y[1], y[0] * y[1]])

        y = np.array([2.0, 3.0])
        J = numerical_jacobian(f, y)
        J_exact = np.array([[4.0, 1.0], [3.0, 2.0]])
        assert np.allclose(J, J_exact, atol=1e-5)


class TestClassifyStability:
    def test_stable_real(self):
        label, eig = classify_stability(np.diag([-1.0, -2.0]))
        assert label == 'stable'
        assert np.all(eig.real < 0)

    def test_unstable_real(self):
        label, eig = classify_stability(np.diag([1.0, -1.0]))
        assert label == 'unstable'

    def test_marginal_at_fold(self):
        label, eig = classify_stability(np.diag([0.0, -1.0]))
        assert label == 'marginal'

    def test_unstable_complex_pair(self):
        # Rotation + slight growth: eigenvalues 0.1 +/- 1j
        J = np.array([[0.1, -1.0], [1.0, 0.1]])
        label, eig = classify_stability(J)
        assert label == 'unstable'
        assert np.any(np.abs(eig.imag) > 0.5)


class TestStommelContinuation:
    """lambda_T >> lambda_S is required for bistability in this model's
    exact formulation -- see the exploration in the conversation that found
    it; the symmetric lambda_T=lambda_S=1 default is provably monostable."""

    @staticmethod
    def _bistable_model():
        return Stommel(alpha=1.0, beta=1.0, k=1.0, lambda_T=5.0, lambda_S=0.2,
                       T_star=1.0, S_star=0.0)

    def test_two_stable_branches_fold_near_known_values(self):
        model = self._bistable_model()
        E_values = np.linspace(-0.5, 1.5, 300)

        branch_low = continuation_curve(model, 'E', E_values, y0_guess=[0.9, 0.3])
        branch_high = continuation_curve(model, 'E', E_values[::-1], y0_guess=[1.0, 1.2])

        assert set(branch_low.stability) == {'stable'}
        assert set(branch_high.stability) == {'stable'}

        # Known fold locations (see conversation exploration), loose tolerance
        # for the coarser grid used here.
        assert branch_low.fold_param == pytest.approx(0.319, abs=0.02)
        assert branch_high.fold_param == pytest.approx(0.201, abs=0.02)

    def test_unstable_middle_branch_found_by_multi_start(self):
        model = self._bistable_model()
        E_mid = 0.26
        y_low, ok_low = find_equilibrium(model, 'E', E_mid, [0.9, 0.3])
        y_high, ok_high = find_equilibrium(model, 'E', E_mid, [1.0, 1.2])
        assert ok_low and ok_high

        found_saddle = False
        for T0 in np.linspace(0.5, 1.3, 6):
            for S0 in np.linspace(-0.2, 1.4, 6):
                y_eq, ok = find_equilibrium(model, 'E', E_mid, [T0, S0])
                if not ok:
                    continue
                if (np.linalg.norm(y_eq - y_low) > 2e-2
                        and np.linalg.norm(y_eq - y_high) > 2e-2):
                    found_saddle = True
                    J = numerical_jacobian(
                        lambda y: np.asarray(model.dydt(0.0, y)), y_eq
                    )
                    label, _ = classify_stability(J)
                    assert label == 'unstable'
                    break
            if found_saddle:
                break
        assert found_saddle, "multi-start scan did not find the third (saddle) root"


class TestMelcher25Continuation:
    """Cross-checks continuation_curve against the model's own hand-derived
    analytic thresholds (compute_stability_thresholds), not just internal
    consistency."""

    ALPHA = -0.4

    def test_folds_match_analytic_thresholds(self):
        model = Melcher25(alpha=self.ALPHA, gamma=1.5, b0=0.625, q0=-9.0, q1=12.0, tau=0.902)
        gamma_values = np.linspace(-3.0, 5.0, 1600)

        db0 = model.b0 - 0.4
        branch_low = continuation_curve(
            model, 'gamma', gamma_values, y0_guess=[db0, (gamma_values[0] - db0) / self.ALPHA],
        )
        db1 = model.b0 + 2.2
        branch_high = continuation_curve(
            model, 'gamma', gamma_values[::-1],
            y0_guess=[db1, (gamma_values[-1] - db1) / self.ALPHA],
        )

        stadial, interstadial = model.compute_stability_thresholds(self.ALPHA)

        # interstadial_threshold is the non-smooth (kink) fold where the
        # high-db branch terminates.
        assert branch_high.state('db')[-1] == pytest.approx(interstadial, abs=0.02)

        # stadial_threshold is the Hopf point partway along the low-db
        # branch (not its terminal fold) -- find the first stability flip.
        stab = branch_low.stability
        flip_idx = next(i for i in range(1, len(stab)) if stab[i] != stab[i - 1])
        hopf_db = branch_low.state('db')[flip_idx]
        hopf_eig = branch_low.eigvals[flip_idx]
        assert hopf_db == pytest.approx(stadial, abs=0.02)
        assert np.any(np.abs(hopf_eig.imag) > 0.1), "expected a complex (Hopf) crossing"


class TestLorenz63Continuation:
    """Also a regression test for the dydt-side-effect bug: Lorenz63.dydt
    mutates self.state_variables as a side effect and crashes if called
    standalone without bookkeeping primed first (see _prime_bookkeeping)."""

    SIGMA = 10.0
    BETA = 8.0 / 3.0

    def test_pitchfork_at_rho_1(self):
        model = Lorenz63(sigma=self.SIGMA, rho=1.5, beta=self.BETA)
        rho_values = np.linspace(0.1, 5.0, 200)
        branch = continuation_curve(model, 'rho', rho_values, y0_guess=[0.0, 0.0, 0.0])

        stab = branch.stability
        flip_idx = next(i for i in range(1, len(stab)) if stab[i] != stab[i - 1])
        assert branch.params[flip_idx] == pytest.approx(1.0, abs=0.05)
        # pitchfork: real eigenvalue crossing, not complex
        assert np.allclose(branch.eigvals[flip_idx].imag, 0.0, atol=1e-6)

    def test_hopf_on_C_plus(self):
        model = Lorenz63(sigma=self.SIGMA, rho=1.5, beta=self.BETA)
        rho_values = np.linspace(1.05, 40.0, 400)
        seed = [np.sqrt(self.BETA * 0.05), np.sqrt(self.BETA * 0.05), 0.05]
        branch = continuation_curve(model, 'rho', rho_values, y0_guess=seed)

        rho_hopf_analytic = (self.SIGMA * (self.SIGMA + self.BETA + 3)
                             / (self.SIGMA - self.BETA - 1))
        stab = branch.stability
        flip_idx = next(i for i in range(1, len(stab)) if stab[i] != stab[i - 1])
        assert branch.params[flip_idx] == pytest.approx(rho_hopf_analytic, abs=0.1)
        assert np.any(np.abs(branch.eigvals[flip_idx].imag) > 1.0), "expected a Hopf crossing"


class TestUnsupportedModels:
    def test_discrete_state_model_raises(self):
        model = Model3(vc=1.4)
        with pytest.raises(ValueError, match='non-integrated state variable'):
            find_equilibrium(model, 'vc', 1.4, [0.5])
