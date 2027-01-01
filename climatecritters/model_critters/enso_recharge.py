"""Jin (1997) ENSO recharge oscillator."""

from __future__ import annotations

import numpy as np

from climatecritters.core.model import Model


__all__ = [
    "Jin1997RO",
]


def _linear_two_state_metrics(a11, a12, a21, a22):
    """Return eigenvalue metrics for one two-state linear system."""
    trace = float(a11 + a22)
    determinant = float(a11 * a22 - a12 * a21)
    root = np.sqrt(complex(trace * trace - 4.0 * determinant))
    eigenvalues = (0.5 * (trace + root), 0.5 * (trace - root))
    angular_frequency = float(max(abs(value.imag) for value in eigenvalues))
    period = np.inf if angular_frequency == 0.0 else 2.0 * np.pi / angular_frequency
    return {
        "eigenvalues": eigenvalues,
        "growth_rate": 0.5 * trace,
        "angular_frequency": angular_frequency,
        "period": float(period),
        "oscillatory": angular_frequency > 0.0,
    }


# Formerly named ENSORechargeOscillator.
class Jin1997RO(Model):
    """Non-dimensional nonlinear recharge oscillator from Jin (1997).

    The state is eastern-Pacific SST anomaly T and thermocline-depth anomaly h:

    dT/dt = R*T + gamma*h - en*(h + b*T)**3

    dh/dt = -r*h - alpha*b*T

    where b = b0*mu and R = gamma*b - c. One model-time unit is two months,
    represented by tscale = 1/6 years.

    Parameters
    ----------
    mu : float or callable or Forcing
        Bjerknes coupling coefficient.
    en : float or callable or Forcing
        Cubic nonlinear damping coefficient.
    c, r : float or callable or Forcing
        SST cooling and thermocline-recharge damping rates.
    alpha, b0, gamma : float or callable or Forcing
        Wind-stress, thermocline-slope, and SST-feedback coefficients.

    References
    ----------
    Jin, F.-F. (1997), Journal of the Atmospheric Sciences, 54, 811-829.
    """

    uses_post_history = True

    def __init__(
        self,
        var_name="jin1997_ro",
        mu=0.7,
        en=0.0,
        c=1.0,
        r=0.25,
        alpha=0.125,
        b0=2.5,
        gamma=0.75,
        state_variables=None,
        diagnostic_variables=None,
        *args,
        **kwargs,
    ):
        if state_variables is None:
            state_variables = ["T", "h"]
        if diagnostic_variables is None:
            diagnostic_variables = []

        super().__init__(
            var_name,
            state_variables=state_variables,
            diagnostic_variables=diagnostic_variables,
            *args,
            **kwargs,
        )

        self.param_values = {
            "mu": mu,
            "en": en,
            "c": c,
            "r": r,
            "alpha": alpha,
            "b0": b0,
            "gamma": gamma,
        }
        for name, value in self.param_values.items():
            setattr(self, name, value)
        self.tscale = 1.0 / 6.0
        self.params = ()

    def _coefficients_at(self, t, state):
        values = {
            name: float(self.get_param_value(name, t, state))
            for name in self.param_values
        }
        values["b"] = values["b0"] * values["mu"]
        values["R"] = values["gamma"] * values["b"] - values["c"]
        return values

    def compute_linear_metrics(self, t=0.0, state=None):
        """Return the origin's linear eigenvalue metrics in model-time units."""
        if state is None:
            state = np.zeros(2, dtype=float)
        p = self._coefficients_at(t, state)
        return _linear_two_state_metrics(
            p["R"], p["gamma"], -p["alpha"] * p["b"], -p["r"]
        )

    def dydt(self, t, state):
        T, h = [float(value) for value in np.asarray(state, dtype=float).reshape(-1)]
        p = self._coefficients_at(t, state)
        dT = p["R"] * T + p["gamma"] * h - p["en"] * (h + p["b"] * T) ** 3
        dh = -p["r"] * h - p["alpha"] * p["b"] * T
        return [dT, dh]
