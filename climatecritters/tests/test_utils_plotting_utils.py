"""Tests for climatecritters.utils.plotting_utils's OverviewPlotBase/SweepPlot.

Organised in tiers:

1. OverviewPlotBase on its own -- the `_frame()` hook is mandatory (a bare
   subclass that doesn't supply it fails exactly where grid layout needs
   data), and the class's own validation (hue_type, limit/style options).
2. SweepPlot construction -- x/y must be real trajectory fields (``time``,
   a diagnostic, or a state variable); validated eagerly at construction,
   not just once wireframe()/plot() is called.
3. wireframe() -- grid shape for row_var/col_var vs. subplot_var/wrap
   (including the wrap-doesn't-divide-evenly hidden-axes case); cell titles
   carry n=, hue count, and the status breakdown.
4. plot() -- draws something into every real axis; categorical hue (default
   palette -> shared fig-level legend; caller-supplied palette -> no shared
   legend, since seaborn draws its own); continuous hue (a Colormap +
   Normalize pair -> shared colorbar instead of a legend; a tuple-valued hue
   with more than one varying component is the one combination continuous
   mode can't resolve on its own, so it raises).
5. tidy() -- auto-plots if wireframe()/plot() weren't called yet; validates
   its own option strings; synchronizes limits across the requested
   grouping; warns (doesn't raise) when 'sleek' is paired with per-axis
   limits, since that combination would hide tick labels that imply a
   shared scale the panel doesn't actually have.
"""
import warnings
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from climatecritters.model_critters.stommel import Stommel
from climatecritters.utils.sweep import Sweep, SweepSpec
from climatecritters.utils.plotting_utils import OverviewPlotBase, SweepPlot

BISTABLE_KWARGS = {"lambda_T": 5.0, "lambda_S": 0.2}


def _sweep(sweep_axes, **overrides):
    kwargs = dict(t_span=(0, 10), y0=[1.0, 0.0], base_kwargs=BISTABLE_KWARGS)
    kwargs.update(overrides)
    spec = SweepSpec(model_cls=Stommel, sweep=sweep_axes, **kwargs)
    sweep = Sweep(spec)
    sweep.submit()
    return sweep


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestOverviewPlotBaseOnItsOwn:
    def test_hue_type_validation(self):
        with pytest.raises(ValueError, match="hue_type"):
            OverviewPlotBase(subplot_groupby={"row_var": "x"}, hue_type="not_a_mode")

    def test_frame_hook_is_mandatory(self):
        base = OverviewPlotBase(subplot_groupby={"row_var": "x"})
        with pytest.raises(NotImplementedError):
            base.wireframe()

    def test_tidy_rejects_bad_option_strings(self):
        # tidy() auto-plots via self.plot() when self.fig is None, which
        # OverviewPlotBase itself doesn't implement -- build the wireframe
        # by hand first so the bad-option check is isolated from that.
        sweep = _sweep({"E": [0.2, 0.3]})
        base = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q").wireframe()
        with pytest.raises(ValueError, match="ylim_by"):
            base.tidy(ylim_by="not_an_option")
        with pytest.raises(ValueError, match="plot_style"):
            base.tidy(plot_style="not_an_option")
        with pytest.raises(ValueError, match="y_axis_side"):
            base.tidy(y_axis_side="not_an_option")


class TestSweepPlotConstruction:
    def test_valid_trajectory_fields_accepted(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q")
        assert plot.x == "time" and plot.y == "q"

    def test_state_variable_is_a_valid_field(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="T")
        assert plot.y == "T"

    def test_unknown_field_raises_at_construction(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        with pytest.raises(ValueError, match="trajectory field"):
            SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="not_a_field")


class TestWireframe:
    def test_row_col_groupby_grid_shape(self):
        sweep = _sweep({"E": [0.2, 0.3]}, method=["RK45", "LSODA"])
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E", "col_var": "method"},
                         x="time", y="q").wireframe()
        assert plot.axs.shape == (2, 2)
        assert all(ax.get_visible() for ax in plot.axs.flat)

    def test_subplot_var_wrap_hides_overflow_cells(self):
        sweep = _sweep({"E": [0.2, 0.25, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"subplot_var": "E", "wrap": 2},
                         x="time", y="q").wireframe()
        assert plot.axs.shape == (2, 2)
        visible = [ax.get_visible() for ax in plot.axs.flat]
        assert visible.count(True) == 3
        assert visible.count(False) == 1

    def test_cell_title_carries_n_hues_and_status(self):
        sweep = _sweep({"E": [0.2, 0.3]}, method=["RK45", "NOT_A_METHOD"])
        plot = SweepPlot(sweep, subplot_groupby={"subplot_var": "E"}, x="time", y="q",
                         hue="method").wireframe()
        title = plot.axs.flat[0].get_title()
        assert "n=2" in title
        assert "2 hues" in title
        assert "done" in title and "error" in title


class TestPlot:
    def test_plot_draws_lines_without_hue(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q").plot()
        for ax in plot.axs.flat:
            assert len(ax.lines) > 0

    def test_categorical_hue_default_palette_builds_shared_legend(self):
        sweep = _sweep({"E": [0.2, 0.3]}, method=["RK45", "LSODA"])
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q",
                         hue="method").plot()
        assert plot._legend is not None
        assert plot._legend.get_title().get_text() == "method"

    def test_categorical_hue_overridden_palette_skips_shared_legend(self):
        sweep = _sweep({"E": [0.2, 0.3]}, method=["RK45", "LSODA"])
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q",
                         hue="method", plot_kwargs={"palette": ["red", "blue"]}).plot()
        assert plot._legend is None

    def test_continuous_hue_on_swept_y0_builds_colorbar_with_state_var_title(self):
        sweep = _sweep({"E": [0.2, 0.3]}, y0=[[1.0, -0.2], [1.0, 0.0], [1.0, 0.5]])
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q",
                         hue="y0", hue_type="continuous",
                         plot_kwargs={"palette": plt.get_cmap("viridis")}).plot()
        assert plot._legend is not None  # a Colorbar, reused as the "legend" slot
        assert plot._legend.ax.yaxis.label.get_text() == "S"

    def test_continuous_hue_with_multiple_varying_components_raises(self):
        sweep = _sweep({"E": [0.2, 0.3]}, y0=[[1.0, -0.2], [1.2, 0.0], [1.4, 0.5]])
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q",
                         hue="y0", hue_type="continuous",
                         plot_kwargs={"palette": plt.get_cmap("viridis")})
        with pytest.raises(ValueError, match="single varying"):
            plot.plot()

    def test_replotting_clears_previous_lines(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q").plot()
        counts_before = [len(ax.lines) for ax in plot.axs.flat]
        plot.plot()
        counts_after = [len(ax.lines) for ax in plot.axs.flat]
        assert counts_before == counts_after


class TestTidy:
    def test_tidy_without_prior_plot_call_plots_first(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q")
        assert plot.fig is None
        plot.tidy()
        assert plot.fig is not None
        assert all(len(ax.lines) > 0 for ax in plot.axs.flat)

    def test_centralized_ylim_matches_across_axes(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q")
        plot.plot()
        plot.tidy(ylim_by="centralized")
        lims = [ax.get_ylim() for ax in plot.axs.flat]
        assert len(set(lims)) == 1

    def test_sleek_with_individual_limits_warns(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q").plot()
        with pytest.warns(UserWarning, match="plot_style='sleek'"):
            plot.tidy(ylim_by="individual", plot_style="sleek")

    def test_sleek_with_centralized_limits_does_not_warn(self):
        sweep = _sweep({"E": [0.2, 0.3]})
        plot = SweepPlot(sweep, subplot_groupby={"row_var": "E"}, x="time", y="q").plot()
        with warnings_as_errors():
            plot.tidy(ylim_by="centralized", xlim_by="centralized", plot_style="sleek")


@contextmanager
def warnings_as_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield
