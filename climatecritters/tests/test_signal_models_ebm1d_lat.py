''' Tests for climatecritters.model_critters.ebm.EBM1DLat

Naming rules:
1. class: Test{filename}{Class}{method} with appropriate camel case
2. function: test_{method}_t{test_id}

Notes on how to test:
0. Make sure [pytest](https://docs.pytest.org) has been installed: `pip install pytest`
1. execute `pytest {directory_path}` in terminal to perform all tests in all testing files inside the specified directory
2. execute `pytest {file_path}` in terminal to perform all tests in the specified file
3. execute `pytest {file_path}::{TestClass}::{test_method}` in terminal to perform a specific test class/method inside the specified file
4. after `pip install pytest-xdist`, one may execute "pytest -n 4" to test in parallel with number of workers specified by `-n`
5. for more details, see https://docs.pytest.org/en/stable/usage.html
'''

import numpy as np

from climatecritters.model_critters import EBM1DLat


class TestSignalModelsEBM1DLat:
    def test_import_and_equilibrate_t0(self):
        model = EBM1DLat(S0=1365.0)
        output = model.integrate(t_span=(0, 200), y0=[15.0])

        assert len(output.diagnostic_variables['Tglobal']) == len(output.time)
        assert len(output.diagnostic_variables['ice_line_lat']) == len(output.time)
        assert np.isclose(output.diagnostic_variables['Tglobal'][-1], 15.0, atol=5.0)

    def test_cold_state_low_latitude_ice_t0(self):
        model = EBM1DLat(S0=1200.0)
        output = model.integrate(t_span=(0, 200), y0=[0.0])

        assert np.isfinite(output.diagnostic_variables['ice_line_lat'][-1])
        assert output.diagnostic_variables['ice_line_lat'][-1] < 40.0

    def test_grid_sizes_t0(self):
        for grid_n in (30, 100):
            model = EBM1DLat(grid_n=grid_n, S0=1365.0)
            output = model.integrate(t_span=(0, 50), y0=[15.0])

            assert len(output.state_variables.dtype.names) == grid_n
            assert np.isfinite(output.diagnostic_variables['Tglobal'][-1])

    def test_option_defaults_match_builtin_t0(self):
        """Passing the built-in physics explicitly changes nothing."""
        reference = EBM1DLat(grid_n=31)
        explicit = EBM1DLat(
            grid_n=31, transport_scale=np.pi / 2,
            albedo=lambda t, state, model: reference.calc_albedo(state, t),
            insolation=lambda t, state, model: reference.annual_mean_insolation(t, state),
        )
        state = np.linspace(-30.0, 25.0, 31)
        np.testing.assert_array_equal(reference.dydt(0.0, state), explicit.dydt(0.0, state))

    def test_custom_albedo_and_insolation_t0(self):
        def albedo(t, state, model):
            return np.where(state <= -10.0, 0.62, 0.3)

        def insolation(t, state, model):
            return np.full(model.grid_n, model.get_param_value('S0', t, state) / 4)

        model = EBM1DLat(grid_n=5, S0=1200.0, albedo=albedo, insolation=insolation)
        state = np.array([-20.0, -5.0, 10.0, -10.0, 0.0])
        np.testing.assert_allclose(model.calc_albedo(state, 0.0), [0.62, 0.3, 0.3, 0.62, 0.3])
        np.testing.assert_allclose(model.annual_mean_insolation(0.0, state), 300.0)

        model.S0 = 1600.0
        np.testing.assert_allclose(model.annual_mean_insolation(0.0, state), 400.0)

    def test_constant_albedo_broadcasts_t0(self):
        model = EBM1DLat(grid_n=7, albedo=0.4)
        np.testing.assert_array_equal(model.calc_albedo(np.zeros(7), 0.0), np.full(7, 0.4))

    def test_transport_scale_t0(self):
        """Diffusion is proportional to transport_scale * D."""
        state = np.linspace(-20.0, 20.0, 21)
        scaled = EBM1DLat(grid_n=21, D=0.55).calc_diffusion(state, 0.0, state)
        plain = EBM1DLat(grid_n=21, D=0.55, transport_scale=1.0).calc_diffusion(state, 0.0, state)
        np.testing.assert_allclose(scaled, plain * np.pi / 2)

    def test_diffusion_matches_exact_solution_t0(self):
        """For T = P2(sin phi), the exact diffusion is -6 * D * P2."""
        model = EBM1DLat(grid_n=181, D=1.0, transport_scale=1.0)
        P2 = (3 * model.x ** 2 - 1) / 2
        np.testing.assert_allclose(model.calc_diffusion(P2, 0.0, P2), -6 * P2, atol=2e-3)

    def test_diffusion_conserves_energy_t0(self):
        """Heat is moved between bands, never created or destroyed."""
        model = EBM1DLat(grid_n=40)
        state = np.random.default_rng(0).uniform(-40.0, 30.0, 40)
        edges = np.sin(np.deg2rad((model.phi[1:] + model.phi[:-1]) / 2))
        band_area = np.diff(np.concatenate(([-1.0], edges, [1.0])))
        assert abs(np.sum(model.calc_diffusion(state, 0.0, state) * band_area)) < 1e-9

    def test_diffusion_responds_to_neighbouring_points_t0(self):
        """A point-to-point zigzag must be smoothed, not ignored."""
        model = EBM1DLat(grid_n=41)
        zigzag = np.where(np.arange(41) % 2 == 0, 1.0, -1.0)
        assert np.all(model.calc_diffusion(zigzag, 0.0, zigzag) * zigzag < 0)
