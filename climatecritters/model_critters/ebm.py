import numpy as np

from ..utils import constants as phys
from ..core.model import Model

__all__ = [
    'EBMBase', 'EBM0D', 'EBM1DLat',
    'OLR_func', 'albedo_func', 'albedo_func1D',
]


# ---------------------------------------------------------------------------
# Module-level physics helpers
# All callables comply with the Model contract: (t), (t, state), or
# (t, state, model) with the first positional arg named 't' or 'time'.
# ---------------------------------------------------------------------------

def _scalar_albedo(T, alpha_ice=0.6, alpha_0=0.3, T1=260., T2=290.):
    """Ice-albedo feedback for a single temperature value (internal helper)."""
    if T < T1:
        return alpha_ice
    if T <= T2:
        r = (T - T2) ** 2 / (T2 - T1) ** 2
        return alpha_0 + (alpha_ice - alpha_0) * r
    return alpha_0


def _olr_stefan_boltzmann(t, state, pRad=650, ps=1000):
    """Stefan-Boltzmann OLR assuming a dry-adiabatic lapse rate (internal helper)."""
    Ts = float(np.asarray(state).reshape(-1)[0])
    Te = (pRad / ps) ** (2. / 7.) * Ts
    return phys.sigma * Te ** 4.


def OLR_func(pRad=650, ps=1000):
    """Return a compliant ``(t, state)`` callable for Stefan-Boltzmann OLR.

    The returned callable computes outgoing longwave radiation by mapping the
    surface temperature to an effective emission temperature using a dry-adiabatic
    pressure scaling, then applying the Stefan-Boltzmann law.

    Parameters
    ----------
    pRad : float, optional
        Radiative pressure level in hPa.  Default is 650.
    ps : float, optional
        Surface pressure in hPa.  Default is 1000.

    Returns
    -------
    func : callable
        A ``(t, state)`` callable compliant with the Model parameter
        contract (see ``contracts/signal_model_contract.md``).  Returns OLR
        in W m⁻².
    """
    def _olr(t, state):
        return _olr_stefan_boltzmann(t, state, pRad, ps)
    return _olr


def albedo_func(t, state, *, alpha_ice=0.6, alpha_0=0.3, T1=260., T2=290.):
    """Temperature-dependent albedo with a smooth ice-line transition.

    Returns a single albedo value based on the global-mean (or scalar)
    temperature.  Fully ice-covered below ``T1``, ice-free above ``T2``,
    with a quadratic blend in between.

    Parameters
    ----------
    t : float
        Current time.  Unused; kept for contract compliance.
    state : float or array-like
        Current temperature.  The first element is used if array-like.
    alpha_ice : float, optional
        Albedo for the cold (ice-covered) state.  Default is 0.6.
    alpha_0 : float, optional
        Albedo for the warm (ice-free) state.  Default is 0.3.
    T1 : float, optional
        Temperature (K) below which full ice albedo applies.  Default is 260.
    T2 : float, optional
        Temperature (K) above which full warm albedo applies.  Default is 290.

    Returns
    -------
    albedo : float
        Planetary albedo in [0, 1].
    """
    Ts = float(np.asarray(state).reshape(-1)[0])
    return _scalar_albedo(Ts, alpha_ice, alpha_0, T1, T2)


def albedo_func1D(t, state, model, *, a2=0.25, alpha_ice=0.6, alpha_0=0.1, T1=260., T2=290.):
    """P2-corrected latitudinal albedo using a Legendre polynomial parameterization.

    Uses the global-mean temperature to set the base albedo via the same
    quadratic ice-line transition as `albedo_func`, then adds a
    second-order Legendre polynomial correction to capture the equator-to-pole
    gradient.  Requires the model to expose a ``phi`` attribute (degrees).

    Parameters
    ----------
    t : float
        Current time.  Unused; kept for contract compliance.
    state : array-like
        Full temperature array of length ``grid_n``.  Global mean is computed
        internally.
    model : EBMBase subclass
        Model instance.  Must have a ``phi`` attribute (latitude in degrees).
    a2 : float, optional
        Amplitude of the P2 Legendre polynomial correction.  Default is 0.25.
    alpha_ice : float, optional
        Albedo for the cold (ice-covered) state.  Default is 0.6.
    alpha_0 : float, optional
        Albedo for the warm (ice-free) state.  Default is 0.1.
    T1 : float, optional
        Temperature (K) below which full ice albedo applies.  Default is 260.
    T2 : float, optional
        Temperature (K) above which full warm albedo applies.  Default is 290.

    Returns
    -------
    albedo : ndarray
        Latitudinal albedo array of length ``grid_n``, one value per grid point.
    """
    phi = model.phi
    Ts = float(np.mean(np.asarray(state, dtype=float)))
    a0 = _scalar_albedo(Ts, alpha_ice, alpha_0, T1, T2)
    P2 = 0.5 * (3 * np.sin(np.deg2rad(phi)) ** 2 - 1)
    return a0 + a2 * P2


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class EBMBase(Model):
    """Shared energy balance physics for all EBM variants.

    Provides default implementations of ``calc_OLR``, ``calc_albedo``, and
    ``calc_C`` that delegate to ``param_values`` via ``get_param_value``.
    Subclasses with different formulations (e.g. ``EBM1DLat`` with Budyko
    linear OLR and an array ice-line albedo) override the relevant
    ``calc_*`` methods.  The external signature ``(self, T, t)`` is shared
    across all variants so user code can call these helpers uniformly.

    Notes
    -----
    This class is not meant to be instantiated directly.  Subclass it and
    override at minimum ``dydt`` and, where needed, the ``calc_*`` helpers.

    See also
    --------
    climatecritters.core.Model : Base class for all ClimateCritters models.
    EBM0D : Zero-dimensional EBM subclass.
    EBM1DLat : Latitudinally-resolved diffusive EBM subclass.
    """

    def calc_OLR(self, T, t):
        """Return OLR at state T and time t (delegates to param_values['OLR'])."""
        return self.get_param_value('OLR', t, T)

    def calc_albedo(self, T, t):
        """Return albedo at state T and time t (delegates to param_values['albedo'])."""
        return self.get_param_value('albedo', t, T)

    def calc_C(self, T, t):
        """Return heat capacity at state T and time t (delegates to param_values['C'])."""
        return self.get_param_value('C', t, T)


# ---------------------------------------------------------------------------
# 0D variant
# ---------------------------------------------------------------------------

class EBM0D(EBMBase):
    """Zero-dimensional energy balance model for global-mean surface temperature.

    Evolves global-mean surface temperature T according to:

        C dT/dt = (1 - alpha) * S0/4 - OLR

    where ``S0`` is the solar constant, ``alpha`` is the planetary albedo,
    and OLR is the outgoing longwave radiation.

    Parameters
    ----------
    state_variables : list of str, optional
        Names of the integrated state variables.  Default is ``['T']``.
    diagnostic_variables : list of str, optional
        Names of diagnostic quantities accumulated during integration.
        Default is ``['albedo', 'absorbed_SW', 'OLR', 'solar_incoming']``.
    var_name : str, optional
        Label for the modeled quantity.  Default is ``'temperature'``.
    OLR : callable or None, optional
        Outgoing longwave radiation.  Must have a compliant signature:
        ``(t)``, ``(t, state)``, or ``(t, state, model)`` with the first
        argument named ``t`` or ``time`` (see
        ``contracts/signal_model_contract.md``).  Default is
        Stefan-Boltzmann via ``OLR_func(pRad=650, ps=1000)``.
    C : float or callable or cc.Forcing, optional
        Heat capacity (W yr m⁻² K⁻¹).  If callable, must follow the
        parameter callable contract.  Default is 4.
    albedo : float or callable or cc.Forcing, optional
        Planetary albedo.  If callable, must follow the parameter callable
        contract.  Default is 0.3.
    S0 : float or callable or cc.Forcing, optional
        Solar constant (W m⁻²).  Default 1365.0.  Pass a time-varying
        orbital signal via ``model.register_forcing('S0', forcing_obj)``.

    Notes
    -----
    State variable is ``T`` (global-mean surface temperature, K).  Diagnostic
    variables ``albedo``, ``absorbed_SW``, ``OLR``, and ``solar_incoming``
    are accumulated step-by-step during integration.

    All parameters support time-varying callables or Forcing objects;
    they are resolved at each timestep via ``get_param_value``.

    See also
    --------
    EBM1DLat : Latitudinally-resolved 1D variant.
    OLR_func : Default OLR callable factory.
    albedo_func : Ice-albedo callable for use as the ``albedo`` parameter.

    References
    ----------
    Budyko, M. I., 1969: The effect of solar radiation variations on the climate
    of the Earth. *Tellus*, 21(5), 611–619,
    [doi:10.3402/tellusa.v21i5.10109](https://doi.org/10.3402/tellusa.v21i5.10109).

    Sellers, W. D., 1969: A global climatic model based on the energy balance of
    the Earth-atmosphere system. *J. Appl. Meteorol.*, 8(3), 392–400,
    [doi:10.1175/1520-0450(1969)008<0392:AGCMBO>2.0.CO;2](https://doi.org/10.1175/1520-0450(1969)008<0392:AGCMBO>2.0.CO;2).
    
    R.T. Pierrehumbert, 2010: Principles of Planetary Climate. *Cambridge University Press*, 
    ISBN 9781139495066. (Chapter 3)
    
    Examples
    --------

    ```python
    import matplotlib.pyplot as plt
    import climatecritters as cc
    from climatecritters.model_critters.ebm import EBM0D

    model = EBM0D(S0=1360.0)
    output = model.integrate(t_span=(0, 500), y0=[288.0], method='RK45')
    ts = output.to_pyleo(var_names=['T'])
    ts.plot()
    plt.savefig('docs/reference/figures/EBM0D_example.png',
                dpi=150, bbox_inches='tight')
    ```

    With a time-varying albedo and custom OLR:

    ```python
    from climatecritters.model_critters.ebm import EBM0D, albedo_func, OLR_func

    model = EBM0D(albedo=albedo_func, OLR=OLR_func(pRad=600))
    ```

    """

    def __init__(self, var_name='temperature', state_variables=None,
                 diagnostic_variables=None, OLR=None, C=4, albedo=0.3, S0=1365.0):
        if state_variables is None:
            state_variables = ['T']
        if diagnostic_variables is None:
            diagnostic_variables = ['albedo', 'absorbed_SW', 'OLR', 'solar_incoming']

        super().__init__(var_name, state_variables=state_variables,
                         diagnostic_variables=diagnostic_variables)

        self.C = C
        self.albedo = albedo
        self.S0 = S0
        self.OLR = OLR if OLR is not None else OLR_func()
        self.param_values = {
            'C': self.C,
            'albedo': self.albedo,
            'OLR': self.OLR,
            'S0': S0,
        }
        self.params = ()

    #: Output and diagnostics are built from the solver trajectory after
    #: integration, so ``dydt`` is side-effect free.
    uses_post_history = True

    def dydt(self, t, x):
        """Evaluate the right-hand side of the ODE at time t and state x.

        Side-effect free: the state history and the diagnostics
        (``albedo``, ``absorbed_SW``, ``OLR``, ``solar_incoming``) are built
        after integration by ``populate_diagnostics_from_history``.

        Parameters
        ----------
        t : float
            Current time.
        x : array-like
            Current state vector.  ``x[0]`` is the global-mean temperature T (K).

        Returns
        -------
        dydt : list of float
            Time-derivatives ``[dT/dt]``.
        """
        tendencies, _ = self._evaluate(t, x)
        return tendencies

    def populate_diagnostics_from_history(self, time, history):
        names = ('albedo', 'absorbed_SW', 'OLR', 'solar_incoming')
        rows = [self.call_with_forcings(t, self._evaluate, t, row)[1]
                for t, row in zip(time, history)]
        self.diagnostic_variables = {
            name: np.array([r[i] for r in rows], dtype=float)
            for i, name in enumerate(names)
        }

    def _evaluate(self, t, x):
        """Return ``([dT/dt], (albedo, absorbed_SW, OLR, solar_incoming))``."""
        T = float(x[0])

        f_solar_incoming = self.get_param_value('S0', t, x)
        albedo = self.calc_albedo(T, t)
        absorbed_SW = (1 - albedo) * f_solar_incoming / 4
        OLR = self.calc_OLR(T, t)
        C = self.calc_C(T, t)
        dTdt = (absorbed_SW - OLR) / C

        return [dTdt], (albedo, absorbed_SW, OLR, f_solar_incoming)


# ---------------------------------------------------------------------------
# 1D latitudinal variant
# ---------------------------------------------------------------------------

class EBM1DLat(EBMBase):
    """Diffusive annual-mean latitudinal energy balance model (Budyko-Sellers type).

    Evolves the zonal-mean temperature profile T(phi) on a latitude grid:

        C dT/dt = S(x)(1 - alpha(T)) - OLR(T) + D * div(grad T)

    where ``x = sin(phi)``, OLR follows the Budyko linear form
    ``(A - CO2_forcing) + B * T``, and diffusion is computed in x-coordinates
    with no-flux polar boundary conditions.

    Parameters
    ----------
    var_name : str, optional
        Label for the modeled quantity.  Default is ``'ebm1d_lat'``.
    grid_n : int, optional
        Number of evenly-spaced latitude grid points from -90° to 90°.
        Must be ≥ 3.  Default is 50.
    C : float or callable or cc.Forcing, optional
        Heat capacity (W yr m⁻² K⁻¹).  Default is 10.0.
    D : float or callable or cc.Forcing, optional
        Meridional diffusion coefficient.  Default is 0.55.
    A : float or callable or cc.Forcing, optional
        Budyko OLR intercept (W m⁻²).  Default is 210.0.
    B : float or callable or cc.Forcing, optional
        Budyko OLR slope (W m⁻² K⁻¹).  Default is 2.0.
    S0 : float or callable or cc.Forcing, optional
        Solar constant (W m⁻²).  Default is 1365.0.
    CO2_forcing : float or callable or cc.Forcing, optional
        Radiative forcing from CO2 (W m⁻²); shifts the OLR intercept down,
        warming the climate.  Default is 0.0.
    albedo : float, array-like, callable, cc.Forcing or None, optional
        Albedo at each latitude.  ``None`` (default) uses the built-in ramp
        described in `calc_albedo`.  A callable such as
        ``albedo(t, state, model)`` can read latitudes from ``model.phi``.
    insolation : float, array-like, callable, cc.Forcing or None, optional
        Annual-mean insolation at each latitude (W m⁻²).  ``None`` (default)
        uses ``S0`` with the built-in P2 distribution described in
        `annual_mean_insolation`.  A supplied value replaces that result
        entirely, so a callable that should respond to ``S0`` must read it
        with ``model.get_param_value('S0', t, state)``.
    transport_scale : float or callable or cc.Forcing, optional
        Factor multiplying ``D`` in the diffusion term.  Default is ``pi/2``.
        Use 1 for the standard form in which ``D`` is the full diffusivity.
    state_variables : list of str, optional
        Names of the integrated state variables.  Defaults to
        ``['T_0', 'T_1', ..., 'T_{grid_n-1}']``.
    diagnostic_variables : list of str, optional
        Names of diagnostic quantities computed from the solved trajectory.
        Default is ``['ice_line_lat', 'Tglobal']``.

    Notes
    -----
    State variables are ``T_0`` through ``T_{grid_n-1}`` (one temperature per
    latitude band, ordered from south pole to north pole).  Diagnostic
    variables ``ice_line_lat`` and ``Tglobal`` are derived after integration.

    ``validate_initial_state`` accepts a scalar and broadcasts it uniformly
    to the full grid.

    All parameters (``C``, ``D``, ``A``, ``B``, ``S0``, ``CO2_forcing``,
    ``albedo``, ``insolation``, ``transport_scale``) are registered in
    ``param_values`` and can be swapped for callables or Forcing objects.
    Callables must follow the contract ``(t)``, ``(t, state)``, or
    ``(t, state, model)``.

    See also
    --------
    EBM0D : Zero-dimensional variant.
    EBMBase : Shared base class.
    albedo_func1D : Latitudinally-resolved albedo callable.

    References
    ----------
    Budyko, M. I., 1969: The effect of solar radiation variations on the climate
    of the Earth. *Tellus*, 21(5), 611–619,
    [doi:10.3402/tellusa.v21i5.10109](https://doi.org/10.3402/tellusa.v21i5.10109).

    Sellers, W. D., 1969: A global climatic model based on the energy balance of
    the Earth-atmosphere system. *J. Appl. Meteorol.*, 8(3), 392–400,
    [doi:10.1175/1520-0450(1969)008<0392:AGCMBO>2.0.CO;2](https://doi.org/10.1175/1520-0450(1969)008<0392:AGCMBO>2.0.CO;2).

    Examples
    --------

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    from climatecritters.model_critters.ebm import EBM1DLat

    grid_n = 50
    model = EBM1DLat(S0=1365.0, grid_n=grid_n)
    output = model.integrate(
        t_span=(0, 200), y0=np.full(grid_n, 15.0), method='RK45'
    )
    # Plot the equilibrium latitude–temperature profile
    T_final = [output.state_variables[f'T_{i}'][-1] for i in range(grid_n)]
    phi = np.linspace(-90, 90, grid_n)
    fig, ax = plt.subplots()
    ax.plot(phi, T_final)
    ax.set_xlabel('Latitude (°)'); ax.set_ylabel('Temperature (°C)')
    plt.savefig('docs/reference/figures/EBM1DLat_example.png',
                dpi=150, bbox_inches='tight')
    ```

    With a CO2 ramp:

    ```python
    import matplotlib.pyplot as plt
    import climatecritters as cc
    from climatecritters.model_critters.ebm import EBM1DLat

    co2_ramp = cc.Forcing.from_sequence([
        cc.forcing.Hold(duration=100, value=0.0),
        cc.forcing.Ramp(duration=100, y0=0.0, yf=4.0, shape='linear'),
    ])
    model_co2 = EBM1DLat(CO2_forcing=co2_ramp, D=0.35)
    output_co2 = model_co2.integrate(t_span=(0, 200), y0=[15.0], method='RK45')
    fig, ax = plt.subplots()
    ax.plot(output_co2.time, output_co2.diagnostic_variables['Tglobal'])
    ax.set_xlabel('time'); ax.set_ylabel('T_global (°C)')
    ax.set_title('EBM1DLat — CO₂ ramp forcing')
    plt.savefig('docs/reference/figures/EBM1DLat_co2_example.png',
                dpi=150, bbox_inches='tight')
    ```

    """

    uses_post_history = True

    def __init__(self, var_name='ebm1d_lat', grid_n=50, C=10.0, D=0.55,
                 A=210.0, B=2.0, S0=1365.0, CO2_forcing=0.0,
                 state_variables=None, diagnostic_variables=None,
                 albedo=None, insolation=None, transport_scale=np.pi / 2.0):
        self.grid_n = int(grid_n)
        if self.grid_n < 3:
            raise ValueError("grid_n must be at least 3.")

        self.phi = np.linspace(-90.0, 90.0, self.grid_n)
        self.x = np.sin(np.deg2rad(self.phi))

        if state_variables is None:
            state_variables = [f'T_{i}' for i in range(self.grid_n)]
        if diagnostic_variables is None:
            diagnostic_variables = ['ice_line_lat', 'Tglobal']

        super().__init__(var_name, state_variables=state_variables,
                         diagnostic_variables=diagnostic_variables)

        self.C = C
        self.D = D
        self.A = A
        self.B = B
        self.S0 = S0
        self.CO2_forcing = CO2_forcing
        self.albedo = albedo
        self.insolation = insolation
        self.transport_scale = transport_scale
        self.param_values = {
            'C': C, 'D': D, 'A': A, 'B': B, 'S0': S0, 'CO2_forcing': CO2_forcing,
            'albedo': albedo, 'insolation': insolation,
            'transport_scale': transport_scale,
        }
        self.params = ()

    def validate_initial_state(self, y0):
        """Validate and normalize the initial temperature profile.

        Overrides `Model.validate_initial_state` to accept a scalar
        initial condition and broadcast it uniformly across the latitude grid.

        Parameters
        ----------
        y0 : float or array-like
            Initial temperature(s).  A scalar is broadcast to all ``grid_n``
            grid points.  An array must have length exactly ``grid_n``.

        Returns
        -------
        y0_arr : ndarray of float, shape (grid_n,)
            Validated and grid-length initial temperature array.
        """
        y0_arr = np.asarray(y0, dtype=float).reshape(-1)
        if y0_arr.size == 1:
            return np.full(self.grid_n, float(y0_arr[0]), dtype=float)
        if y0_arr.size != self.grid_n:
            raise ValueError(
                f"Initial state length {y0_arr.size} does not match grid_n ({self.grid_n})."
            )
        return y0_arr

    def calc_albedo(self, T, t):
        """Return the ``albedo`` parameter, or the built-in ramp if it is None.

        Overrides `EBMBase.calc_albedo`.  In the built-in ramp, each grid point
        is assigned an albedo based on local temperature: 0.6 below -10 °C,
        0.3 above 0 °C, and a linear blend in between.

        Parameters
        ----------
        T : array-like, shape (grid_n,)
            Current temperature profile (°C or K — the threshold values
            -10 and 0 assume °C; ensure consistency with initial conditions).
        t : float
            Current time, passed to the ``albedo`` parameter if one is set.

        Returns
        -------
        albedo : ndarray of float, shape (grid_n,)
            Albedo at each latitude grid point; in [0.3, 0.6] for the
            built-in ramp.
        """
        if self.param_values['albedo'] is not None:
            return self.get_param_vector('albedo', t, T, self.grid_n)
        temperature = np.asarray(T, dtype=float)
        albedo = np.empty_like(temperature)
        cold = temperature < -10.0
        warm = temperature > 0.0
        transition = (~cold) & (~warm)
        albedo[cold] = 0.6
        albedo[warm] = 0.3
        albedo[transition] = 0.6 - 0.3 * ((temperature[transition] + 10.0) / 10.0)
        return albedo

    def calc_OLR(self, T, t):
        """Compute the Budyko linear OLR: ``(A - CO2_forcing) + B * T``.

        Overrides `EBMBase.calc_OLR`.  Parameters ``A``, ``B``, and
        ``CO2_forcing`` are resolved through ``get_param_value``, so they can
        be time-varying or Forcing objects.

        Parameters
        ----------
        T : array-like, shape (grid_n,)
            Current temperature profile.
        t : float
            Current time, passed to ``get_param_value`` for time-varying params.

        Returns
        -------
        olr : ndarray of float, shape (grid_n,)
            Outgoing longwave radiation at each latitude grid point (W m⁻²).
        """
        A = self.get_param_value('A', t, T)
        CO2_forcing = self.get_param_value('CO2_forcing', t, T)
        B = self.get_param_value('B', t, T)
        return (A - CO2_forcing) + B * T

    def annual_mean_insolation(self, t, state):
        """Return the ``insolation`` parameter, or a P2 distribution if it is None.

        The built-in distribution approximates the zonal-mean annual-mean
        solar radiation as:

            S(x) = (S0 / 4) * s(x),    s(x) = 1 - 0.482 * P2(sin phi)

        where P2 is the second Legendre polynomial and x = sin(phi).

        Parameters
        ----------
        t : float
            Current time, passed to ``get_param_value`` for time-varying S0.
        state : array-like
            Current state vector (used only to satisfy the callable contract
            when resolving ``S0``).

        Returns
        -------
        insolation : ndarray of float, shape (grid_n,)
            Annual-mean insolation at each latitude grid point (W m⁻²).
        """
        if self.param_values['insolation'] is not None:
            return self.get_param_vector('insolation', t, state, self.grid_n)
        sin_phi = self.x
        s = 1.0 - 0.482 * (3.0 * sin_phi ** 2 - 1.0) / 2.0
        S0 = self.get_param_value('S0', t, state)
        return 0.25 * S0 * s

    def calc_diffusion(self, temperature, t, state):
        """Compute meridional heat diffusion in x = sin(phi) coordinates.

        The heat flux is evaluated halfway between neighbouring grid points,
        and each point gains the difference between the flux entering and the
        flux leaving its latitude band.  No flux crosses the poles, so
        diffusion moves heat without creating or destroying any.

        Parameters
        ----------
        temperature : array-like, shape (grid_n,)
            Current temperature profile.
        t : float
            Current time, passed to ``get_param_value`` for time-varying D.
        state : array-like
            Current full state vector (used only to satisfy the callable
            contract when resolving ``D``).

        Returns
        -------
        diffusion : ndarray of float, shape (grid_n,)
            Diffusive heat flux convergence at each grid point (W m⁻²),
            scaled by ``transport_scale``.
        """
        D = self.get_param_value('D', t, state) * self.get_param_value('transport_scale', t, state)
        phi = np.deg2rad(self.phi)
        phi_edge = 0.5 * (phi[1:] + phi[:-1])
        flux = np.zeros(self.grid_n + 1)
        flux[1:-1] = np.cos(phi_edge) * np.diff(temperature) / np.diff(phi)
        x_edge = np.concatenate(([-1.0], np.sin(phi_edge), [1.0]))
        return D * np.diff(flux) / np.diff(x_edge)

    def calc_global_mean(self, temperature):
        """Compute the cosine-weighted global mean temperature.

        Parameters
        ----------
        temperature : array-like, shape (grid_n,)
            Zonal-mean temperature profile at one timestep.

        Returns
        -------
        Tglobal : float
            Area-weighted global mean temperature in the same units as input.
        """
        weights = np.cos(np.deg2rad(self.phi))
        return float(np.average(np.asarray(temperature, dtype=float), weights=weights))

    def calc_ice_line_lat(self, temperature):
        """Interpolate the ice-line latitude from the temperature profile.

        Defines the ice line as the -10 °C isotherm.  Computes the ice-line
        latitude independently in each hemisphere using linear interpolation
        between the two adjacent grid points that straddle the threshold, then
        returns the average of the two hemispheric values.

        Special cases: returns 90° if a hemisphere is entirely above the
        threshold (no ice) and 0° if entirely at or below it (full ice cover).

        Parameters
        ----------
        temperature : array-like, shape (grid_n,)
            Zonal-mean temperature profile at one timestep.

        Returns
        -------
        ice_line_lat : float
            Mean hemispheric ice-line latitude in degrees from the equator
            (range [0°, 90°]).
        """
        temperature = np.asarray(temperature, dtype=float)
        threshold = -10.0
        abs_phi = np.abs(self.phi)
        hemi_edges = []

        for mask in (self.phi >= 0.0, self.phi <= 0.0):
            phi_side = abs_phi[mask]
            temp_side = temperature[mask]
            order = np.argsort(phi_side)
            phi_side = phi_side[order]
            temp_side = temp_side[order]

            # Guard against NaN values (e.g. from unstable integrations)
            valid = np.isfinite(temp_side)
            if not np.any(valid):
                hemi_edges.append(90.0)
                continue
            phi_side  = phi_side[valid]
            temp_side = temp_side[valid]

            if np.all(temp_side > threshold):
                hemi_edges.append(90.0)
                continue
            if np.all(temp_side <= threshold):
                hemi_edges.append(0.0)
                continue

            cold_idx = np.where(temp_side <= threshold)[0][0]
            if cold_idx == 0:
                hemi_edges.append(0.0)
                continue
            warm_idx = cold_idx - 1
            t_warm = temp_side[warm_idx]
            t_cold = temp_side[cold_idx]
            phi_warm = phi_side[warm_idx]
            phi_cold = phi_side[cold_idx]
            frac = (threshold - t_warm) / (t_cold - t_warm)
            hemi_edges.append(float(phi_warm + frac * (phi_cold - phi_warm)))

        return float(np.mean(hemi_edges))

    def dydt(self, t, state):
        """Evaluate the right-hand side of the PDE at time t and state.

        Computes the net energy flux at each latitude grid point from
        insolation, ice-albedo feedback, Budyko OLR, and meridional diffusion.

        This method has **no side effects**: because ``uses_post_history = True``,
        all output is derived from the full solved trajectory in
        `EBM1DLat.populate_diagnostics_from_history` rather than accumulated here.

        Parameters
        ----------
        t : float
            Current time.
        state : array-like, shape (grid_n,)
            Current zonal-mean temperature profile.

        Returns
        -------
        dTdt : ndarray of float, shape (grid_n,)
            Time-derivative of the temperature at each latitude grid point.
        """
        temperature = np.asarray(state, dtype=float)
        C = self.calc_C(temperature, t)
        insolation = self.annual_mean_insolation(t, state)
        albedo = self.calc_albedo(temperature, t)
        absorbed_sw = insolation * (1.0 - albedo)
        olr = self.calc_OLR(temperature, t)
        diffusion = self.calc_diffusion(temperature, t, state)
        return (absorbed_sw - olr + diffusion) / C

    def populate_diagnostics_from_history(self, time, history):
        """Compute diagnostic variables from the full solved trajectory.

        Called automatically by `Model.post_integrate` after the
        solver completes.  Populates ``self.diagnostic_variables`` with the
        global-mean temperature and ice-line latitude at every timestep.

        Parameters
        ----------
        time : array-like, shape (n_steps,)
            Solver time axis.
        history : ndarray, shape (n_steps, grid_n)
            Full temperature trajectory; each row is the temperature profile
            at one timestep.
        """
        self.diagnostic_variables['Tglobal'] = np.array(
            [self.calc_global_mean(row) for row in history], dtype=float,
        )
        self.diagnostic_variables['ice_line_lat'] = np.array(
            [self.calc_ice_line_lat(row) for row in history], dtype=float,
        )
