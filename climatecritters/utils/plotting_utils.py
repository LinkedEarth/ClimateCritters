"""General-purpose plotting utilities for the climatecritters package.

`OverviewPlotBase` / `SweepPlot` -- a grid-of-axes overview plot, visualizing
a `Sweep`:

Layout (how many subplots, how arranged) is built by hand with matplotlib's
GridSpec; rendering (what's drawn in one axis) is handed to seaborn via
`ax=`. `.wireframe()` builds the real figure/GridSpec/axes -- titled, no data
-- and `.plot()` reuses that exact object and fills it, so the wireframe is
never a separate preview that could drift from the real plot.

x and y are always trajectory fields: `"time"`, a diagnostic variable, or a
state variable name on the model, resolved per-run from each combination's
Output. (An earlier version also allowed both to be `sweep.catalog` columns
instead -- "catalog mode" -- but the only thing that was actually plottable
that way was a sweep's own axes against each other, e.g. alpha vs lambda_T,
which shows the grid's structure, not model behavior; a genuinely useful
catalog-column plot needs a computed metric column, via `extract_metrics`.
Dropped rather than kept as a half-useful mode.)

What `sweep.catalog` alone *is* useful for without `submit()`: knowing what
will land in each subplot before paying to render it. `.wireframe()`
annotates every cell with how many runs match it, how many distinct hue
values (will this be 21 overlapping lines?), and the status breakdown
(pending/done/error) -- all read straight from the catalog.

`OverviewPlotBase` / `SweepPlot` split: the grid-of-axes lifecycle itself
(GridSpec + colorbar-column layout, the shared-legend/colorbar bookkeeping,
and all of `tidy()`'s post-processing) never touches `Sweep` at all -- it
only ever reads `self.fig`/`self.axs`/`self._cell_labels` or a subclass-
supplied `DataFrame`. That part lives on `OverviewPlotBase`, which depends
on nothing Sweep-specific and is meant to be reused by a future second
subclass with its own data source. `SweepPlot` supplies the only genuinely
Sweep-specific pieces: resolving `x`/`y` against a model's trajectory
fields, and pulling per-run data out of `sweep.get()` to draw it. A future
second subclass would get the grid/tidy/show machinery for free by
supplying the same few hooks (`_frame()`, and optionally
`_validate()`/`_extra_title()`/`_legend_title()`).
"""
from __future__ import annotations

import warnings
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize
from matplotlib.lines import Line2D

__all__ = ['OverviewPlotBase', 'SweepPlot', 'plot_solvers']

_PLOT_FNS = {"line": sns.lineplot, "scatter": sns.scatterplot}
_HUE_TYPES = {None, "categorical", "continuous"}


def _resolve_colormap(palette):
    """A palette value -> a Colormap object. Accepts an actual Colormap
    (passed straight through) or a registered colormap NAME string (resolved
    via `plt.get_cmap`, the stable public entry point -- not the deprecated
    `matplotlib.cm.get_cmap`). A bare name is deliberately not enough on its
    own to trigger continuous mode (see `OverviewPlotBase._hue_mode`):
    "deep" and "viridis" are both valid strings, but one is a discrete
    qualitative palette and one is a continuous colormap, and this function
    has no way to tell them apart -- callers decide that via `hue_type`, not
    here."""
    if isinstance(palette, Colormap):
        return palette
    return plt.get_cmap(palette or "viridis")


def _hue_scalar(value, varying):
    """The single numeric value a continuous hue needs, from a (possibly
    tuple-valued) catalog value."""
    if varying is None:
        return value
    if len(varying) == 1:
        return value[varying[0]]
    raise ValueError(
        f"Continuous hue needs a single varying numeric component; {value!r} has "
        f"multiple varying positions {varying}. Use hue_type='categorical' instead."
    )


def _resolve_grid(groupby_spec, frame):
    """`groupby_spec, frame -> (n_rows, n_cols, cells)`.

    `cells` is a list of `(i, j, label)` where `label` is a `{var: value}`
    dict identifying that cell's filter criteria (and its title). `frame` is
    whatever DataFrame the plot's `_frame()` hook supplies -- a `Sweep`'s
    `catalog` today, potentially something else for a future subclass.
    Shared by subplot_groupby now; reusable one level up for a future
    subfigure_groupby.
    """
    if "subplot_var" in groupby_spec:
        var = groupby_spec["subplot_var"]
        values = sorted(frame[var].unique())
        wrap = groupby_spec.get("wrap", len(values))
        n_cols = max(1, min(wrap, len(values)))
        n_rows = ceil(len(values) / n_cols)
        cells = [(idx // n_cols, idx % n_cols, {var: v}) for idx, v in enumerate(values)]
        return n_rows, n_cols, cells

    if "row_var" in groupby_spec or "col_var" in groupby_spec:
        row_var = groupby_spec.get("row_var")
        col_var = groupby_spec.get("col_var")
        row_values = sorted(frame[row_var].unique()) if row_var else [None]
        col_values = sorted(frame[col_var].unique()) if col_var else [None]
        cells = []
        for i, rv in enumerate(row_values):
            for j, cv in enumerate(col_values):
                label = {}
                if row_var is not None:
                    label[row_var] = rv
                if col_var is not None:
                    label[col_var] = cv
                cells.append((i, j, label))
        return len(row_values), len(col_values), cells

    raise ValueError(
        "subplot_groupby must be {'row_var':..., 'col_var':...} or "
        "{'subplot_var':..., 'wrap':...}."
    )


def _varying_positions(values):
    """Positions of a tuple-valued hue axis that actually vary across
    `values` (e.g. y0=(1.0, S0) with T0 fixed -> [1], not [0, 1]). `None` if
    `values` aren't tuples -- nothing to simplify."""
    if not values or not isinstance(values[0], tuple):
        return None
    length = len(values[0])
    return [i for i in range(length) if len({v[i] for v in values}) > 1] or list(range(length))


def _tick_bounds(ticks, lim):
    """The (first, last) tick that actually falls within `lim` -- the span a
    "floating" spine should cover, instead of running the axis's full
    length past the outermost labeled value. `None` if fewer than two ticks
    land inside `lim` (nothing sensible to bound)."""
    lo, hi = min(lim), max(lim)
    visible = [t for t in ticks if lo <= t <= hi]
    return (min(visible), max(visible)) if len(visible) >= 2 else None


def _hue_label(value, varying):
    if varying is None:
        return str(value)
    if len(varying) == 1:
        return str(value[varying[0]])
    return str(tuple(value[i] for i in varying))


class OverviewPlotBase:
    """Grid-of-axes plot lifecycle: `.wireframe()` builds the skeleton (the
    real `Figure`/`GridSpec`/`Axes`, titled, no data), `.plot()` fills it,
    `.tidy()` post-processes it, `.show()` displays it.

    Deliberately holds no reference to any particular data source -- a
    subclass supplies `_frame()` (the `DataFrame` that drives grid
    resolution, cell titles, and hue-value enumeration) and does its own
    data-fetching and drawing in its own `plot()`, which can lean on
    `_resolve_hue_palette()`/`_build_legend()`/`_clear_legend()` below for
    the hue/legend/colorbar bookkeeping shared by any subclass. Two more
    hooks are optional: `_extra_title(label, sub_frame)` lets a subclass
    append to the generic "n=.., k hues" cell title (e.g. `SweepPlot`'s
    pending/done/error breakdown), and `_legend_title(varying)` lets a
    subclass rename the legend/colorbar title away from the bare `hue`
    column name (e.g. `SweepPlot`'s swept-`y0` -> real state-variable name).
    `_validate()` is a third optional hook, called by `_resolve()` (itself
    called by both the subclass's own `__init__`, to validate eagerly, and
    by `wireframe()`, to re-validate after attributes are edited by hand).

    Parameters
    ----------
    subplot_groupby : dict
        `{'row_var':, 'col_var':}` or `{'subplot_var':, 'wrap':}`, resolved
        against `_frame()`'s columns.
    hue : str, optional
        A `_frame()` column. One shared color per value, one shared legend
        across all subplots -- or, in continuous mode, one shared colorbar
        instead (see `hue_type`).
    hue_type : {None, 'categorical', 'continuous'}, default None
        None (default) infers from `plot_kwargs["palette"]`'s *type*: an
        actual `Colormap` object means continuous, anything else (a string,
        a list of colors, or nothing) means categorical -- so nothing
        changes for existing categorical callers. A bare colormap NAME
        string is deliberately never auto-detected as continuous (``"deep"``
        and ``"viridis"`` are both strings, but one is a discrete palette),
        so reaching continuous mode with just a name requires
        ``hue_type="continuous"`` explicitly -- which also lets `plot_kwargs
        ["palette"]` be a plain string (e.g. ``"viridis"``), resolved
        internally via `plt.get_cmap`. ``hue_type="categorical"`` forces
        categorical even if `palette` is a `Colormap` object (sampled into
        discrete swatches ourselves, same as any other categorical palette).
        Continuous mode needs a single varying numeric hue value per
        combination -- a swept `y0` with exactly one varying component
        works; one with several does not (raises `ValueError`).
    kind : {'line', 'scatter'}, default 'line'
    figsize_per_cell : (float, float), default (3.5, 3)
    gridspec_kwargs : dict, optional
        Forwarded to `Figure.add_gridspec` (``wspace``, ``hspace``,
        ``width_ratios``, ``height_ratios``, ...).
    plot_kwargs : dict, optional
        Forwarded to the underlying seaborn call (``linewidth``, ``alpha``,
        ``markers``, ``errorbar``, ... -- whatever the chosen `kind` accepts).
        Passing ``palette`` here overrides the default discrete, one-color-
        per-hue-value mapping; when overridden, the shared cross-subplot
        legend is skipped too (we can no longer know what colors were used),
        and seaborn draws its own per-axis legend instead.

    Attributes
    ----------
    fig : matplotlib.figure.Figure
    axs : numpy.ndarray of Axes, shape (n_rows, n_cols)
        Set by `wireframe()`. Grid positions with no combination mapped to
        them (possible with ``{'subplot_var':, 'wrap':}`` when the count
        doesn't divide evenly) are real but hidden `Axes`, so the shape is
        always the full grid.

    Notes
    -----
    Every constructor argument is also a plain, mutable attribute. Change one
    and call `wireframe()` again to rebuild the layout from scratch, or just
    call `plot()` again to re-fill the existing layout (e.g. after editing
    `plot_kwargs`, `hue`, or `kind`).
    """

    def __init__(self, subplot_groupby, hue=None, hue_type=None, kind="line",
                 figsize_per_cell=(3.5, 3), gridspec_kwargs=None, plot_kwargs=None):
        if hue_type not in _HUE_TYPES:
            raise ValueError(f"hue_type must be one of {sorted(t for t in _HUE_TYPES if t)}")
        self.subplot_groupby = subplot_groupby
        self.hue = hue
        self.hue_type = hue_type
        self.kind = kind
        self.figsize_per_cell = figsize_per_cell
        self.gridspec_kwargs = dict(gridspec_kwargs or {})
        self.plot_kwargs = dict(plot_kwargs or {})

        self.fig = None
        self.axs = None
        self._cax = None
        self._cell_labels = None
        self._legend = None

    # ------------------------------------------------------------------ #
    # subclass hooks
    # ------------------------------------------------------------------ #
    def _frame(self):
        """The DataFrame driving grid resolution, cell titles, and hue-value
        enumeration (a `Sweep`'s `catalog`, for `SweepPlot`). Must be
        supplied by a subclass."""
        raise NotImplementedError

    def _validate(self):
        """Optional: eager validation of attributes `wireframe()` doesn't
        itself check (e.g. `SweepPlot`'s x/y trajectory-field names). Called
        by `_resolve()`, so it fires both at construction (whenever a
        subclass's own `__init__` calls `_resolve()`) and on every
        `wireframe()` call, which re-validates after by-hand attribute
        edits. No-op by default."""
        return None

    def _extra_title(self, label, sub_frame):
        """Optional: text appended to the generic "n=.., k hues" cell title
        (e.g. `SweepPlot`'s pending/done/error breakdown). `sub_frame` is
        `_frame()` already filtered to this cell. No-op (``None``) by
        default."""
        return None

    def _legend_title(self, varying):
        """Optional: the legend/colorbar title, given the hue axis's varying
        tuple positions (see `_varying_positions`). Defaults to the bare
        `hue` column name; `SweepPlot` overrides this for a swept `y0` axis,
        naming the real state variable instead."""
        return self.hue

    # ------------------------------------------------------------------ #
    # hue / legend bookkeeping (shared by any subclass's plot())
    # ------------------------------------------------------------------ #
    def _hue_mode(self):
        """None (no hue), 'categorical', or 'continuous' -- computable from
        attributes alone, no data needed, so wireframe() can decide whether
        to reserve a colorbar column before anything is plotted."""
        if not self.hue:
            return None
        if self.hue_type is not None:
            return self.hue_type
        return "continuous" if isinstance(self.plot_kwargs.get("palette"), Colormap) else "categorical"

    def _resolve_hue_palette(self):
        """Hue setup shared by any subclass's `plot()`: the hue mode plus,
        for a categorical hue, a `{value: color}` palette dict (``None`` if
        the caller supplied their own `plot_kwargs["palette"]`, in which
        case `palette_overridden` is True and seaborn draws its own per-axis
        legend instead); for a continuous hue, a `Colormap` + `Normalize`
        pair instead of a palette dict.

        Returns
        -------
        (hue_mode, palette, varying, cmap, norm, palette_overridden)
        """
        hue_mode = self._hue_mode()
        palette, varying, cmap, norm = None, None, None, None
        palette_overridden = False
        if self.hue:
            hue_values = sorted(self._frame()[self.hue].unique())
            varying = _varying_positions(hue_values)
            if hue_mode == "continuous":
                cmap = _resolve_colormap(self.plot_kwargs.get("palette"))
                scalars = [_hue_scalar(v, varying) for v in hue_values]
                norm = Normalize(vmin=min(scalars), vmax=max(scalars))
            else:
                raw_palette = self.plot_kwargs.get("palette")
                if isinstance(raw_palette, Colormap):
                    # Seaborn's categorical mapping can't consume a Colormap
                    # object directly either (same crash as the continuous
                    # path would hit) -- sample it into discrete colors
                    # ourselves, same as the no-palette-given default below.
                    colors = [raw_palette(t) for t in np.linspace(0, 1, len(hue_values))]
                    palette = dict(zip(hue_values, colors))
                elif "palette" in self.plot_kwargs:
                    # A string/list the caller supplied: seaborn already
                    # understands it natively, so hand it off as-is and skip
                    # our own legend (we can't know what colors it produced).
                    palette_overridden = True
                else:
                    palette = dict(zip(hue_values, sns.color_palette(n_colors=len(hue_values))))
        return hue_mode, palette, varying, cmap, norm, palette_overridden

    def _clear_legend(self):
        """Drop whatever legend/colorbar the previous `plot()` call built,
        before rebuilding it. Colorbar.remove() actually destroys its Axes
        (not just its artists), which would permanently kill the reserved
        gridspec cell on a second `plot()` -- so the reserved `_cax`, once
        built in `wireframe()`, is never removed, only cleared/hidden and
        reused."""
        if self._cax is not None:
            self._cax.clear()
            self._cax.set_visible(False)
        elif self._legend is not None:
            self._legend.remove()
        self._legend = None

    def _build_legend(self, hue_mode, palette, varying, cmap, norm):
        """The shared cross-subplot legend (categorical) or colorbar
        (continuous), built once after every subplot has been filled.
        No-op if there's no hue, or the hue's palette was overridden by the
        caller (seaborn drew its own per-axis legend in that case)."""
        legend_title = self._legend_title(varying)

        if hue_mode == "continuous":
            mappable = ScalarMappable(norm=norm, cmap=cmap)
            if self._cax is not None:
                self._cax.set_visible(True)
                self._legend = self.fig.colorbar(mappable, cax=self._cax, label=legend_title)
            else:
                self._legend = self.fig.colorbar(mappable, ax=list(self.axs.flat), label=legend_title)
            # Default label rotation (90, reads bottom-to-top) is the
            # left-axis convention; flipped 180 degrees (270) to read
            # top-to-bottom, matching the right-side data-panel axis label
            # (see _apply_sleek's y_axis_side='right' branch).
            self._legend.ax.yaxis.label.set_rotation(270)
            self._legend.ax.yaxis.label.set_verticalalignment("bottom")
        elif self.hue and palette:
            is_line = self.kind == "line"
            handles = [
                Line2D([0], [0], color=c, label=_hue_label(v, varying)) if is_line
                else Line2D([0], [0], marker="o", linestyle="", color=c, label=_hue_label(v, varying))
                for v, c in palette.items()
            ]
            self._legend = self.fig.legend(handles=handles, title=legend_title,
                                            loc="center left", bbox_to_anchor=(1.0, 0.5))

    # ------------------------------------------------------------------ #
    # grid layout / cell titles
    # ------------------------------------------------------------------ #
    def _resolve(self):
        """Validate (via the `_validate()` hook) and resolve the grid layout
        against `_frame()`. Called by a subclass's own `__init__` (so
        construction-time errors surface immediately) and again by
        `wireframe()` (so by-hand attribute edits get re-validated and
        re-laid-out before the figure is rebuilt)."""
        self._validate()
        return _resolve_grid(self.subplot_groupby, self._frame())

    def _cell_mask(self, label):
        frame = self._frame()
        mask = pd.Series(True, index=frame.index)
        for key, value in label.items():
            mask &= frame[key] == value
        return mask

    def _title_for(self, label):
        """Cell title: the groupby label, plus a live `_frame()`-only
        summary -- row count, hue cardinality, and whatever `_extra_title`
        adds -- so a caller can see what will land in this subplot before
        any data is pulled."""
        sub_frame = self._frame()[self._cell_mask(label)]
        parts = [f"n={len(sub_frame)}"]
        if self.hue:
            parts.append(f"{sub_frame[self.hue].nunique()} hues")
        extra = self._extra_title(label, sub_frame)
        if extra:
            parts.append(extra)
        label_str = ", ".join(f"{k}={v}" for k, v in label.items())
        return f"{label_str}\n" + " | ".join(parts)

    # ------------------------------------------------------------------ #
    # wireframe / show
    # ------------------------------------------------------------------ #
    def wireframe(self) -> "OverviewPlotBase":
        """(Re)build the real figure/GridSpec/axs -- titled, no data drawn.

        Re-resolves `subplot_groupby`/`hue`/`kind` (and whatever `_validate`
        checks) against current attribute values, so changing one and
        calling this again rebuilds the layout from scratch (discarding any
        previous figure).
        """
        n_rows, n_cols, cells = self._resolve()
        needs_colorbar = self._hue_mode() == "continuous"

        gs_kwargs = dict(self.gridspec_kwargs)
        total_cols = n_cols
        fig_width = self.figsize_per_cell[0] * n_cols
        if needs_colorbar:
            # A colorbar must get its own reserved GridSpec column at layout
            # time -- fig.colorbar(mappable, ax=existing_axis) would instead
            # shrink/steal space from whatever axis it's given. Its width is
            # 0.05 of one data subplot's own width_ratio (not scaled by
            # n_cols -- that previously made the column wider as the grid
            # grew, when it should stay a thin sliver regardless of n_cols).
            total_cols = n_cols + 1
            data_ratios = list(gs_kwargs.pop("width_ratios", [1] * n_cols))
            one_subplot = sum(data_ratios) / len(data_ratios)
            colorbar_ratio = 0.05 * one_subplot
            gs_kwargs["width_ratios"] = data_ratios + [colorbar_ratio]
            fig_width += self.figsize_per_cell[0] * colorbar_ratio
        fig = plt.figure(
            figsize=(fig_width, self.figsize_per_cell[1] * n_rows),
            constrained_layout=True,
        )
        gs = fig.add_gridspec(n_rows, total_cols, **gs_kwargs)

        axs = np.empty((n_rows, n_cols), dtype=object)
        cell_labels = {}
        for i, j, label in cells:
            ax = fig.add_subplot(gs[i, j])
            ax.set_title(self._title_for(label), fontsize=9)
            axs[i, j] = ax
            cell_labels[(i, j)] = label
        for i in range(n_rows):
            for j in range(n_cols):
                if axs[i, j] is None:  # unfilled grid position (wrap doesn't divide evenly)
                    ax = fig.add_subplot(gs[i, j])
                    ax.set_visible(False)
                    axs[i, j] = ax

        self.fig, self.axs = fig, axs
        self._cax = fig.add_subplot(gs[:, n_cols]) if needs_colorbar else None
        self._cell_labels = cell_labels
        self._legend = None
        return self

    def show(self):
        """Display `self.fig`, bypassing a notebook auto-close trap: once a
        Figure has been shown via `plt.show()`, Jupyter's inline backend
        closes it and drops it from pyplot's figure registry, so a *later*
        `plt.show()` call -- e.g. after `tidy()` edits the same Figure in
        place -- silently does nothing for it (pyplot has nothing left to
        redraw, even though the Figure object itself was updated correctly).
        `IPython.display.display(self.fig)` instead displays that exact
        Figure object directly, independent of pyplot's own bookkeeping.
        Falls back to `plt.show()` outside IPython (e.g. a plain script)."""
        try:
            from IPython.display import display
        except ImportError:
            plt.show()
            return self
        display(self.fig)
        return self

    # ------------------------------------------------------------------ #
    # tidy
    # ------------------------------------------------------------------ #
    _LIM_BY_OPTIONS = {"individual", "centralized", "row", "col"}
    _PLOT_STYLES = {None, "sleek", "normal"}
    _Y_AXIS_SIDES = {"left", "right"}

    def tidy(self, ylim_by="individual", xlim_by="individual", plot_style=None,
             y_axis_side="left") -> "OverviewPlotBase":
        """Post-process the already-filled grid: shared axis limits and/or a
        decluttered look. Call this *last*, after `plot()` -- it edits
        `self.axs` in place rather than rebuilding, so a later
        `wireframe()`/`plot()` call discards whatever `tidy()` did, same as
        it discards any other by-hand edit to the axes.

        Parameters
        ----------
        ylim_by, xlim_by : {'individual', 'centralized', 'row', 'col'}
            'individual' (default) leaves each axis's own autoscaled limits
            alone. 'centralized' gives every axis the same limits (the
            min/max across all of them). 'row'/'col' share limits only
            within each row/column of the grid.
        plot_style : {None, 'sleek', 'normal'}, default None
            None leaves every axis as `plot()` left it. `'sleek'` strips
            top/right spines everywhere and, on every axis that isn't the
            bottom-most in its column / the kept edge column in its row
            (see `y_axis_side`), hides the x/y tick marks, tick labels, and
            axis label -- they'd be redundant once the axes genuinely share
            a scale. Pairing this with 'individual' limits is usually
            misleading, since the hidden labels would imply a scale the
            panel doesn't actually have; a warning is raised in that case,
            not an error. `'normal'` is the conservative middle ground:
            strips top/right spines for a cleaner look but leaves every
            axis's own left spine, ticks, labels, and y-axis fully intact --
            nothing is hidden, so it's unaffected by (and never warns about)
            `ylim_by`/`xlim_by`.
        y_axis_side : {'left', 'right'}, default 'left'
            Only meaningful with ``plot_style='sleek'``. 'left' (default,
            matches prior behavior) keeps the shown y-axis on the left-most
            real column of each row. 'right' moves it to the right-most real
            column instead (ticks and label moved to that side via
            `Axes.yaxis.tick_right()`), with every other column's y-axis
            fully suppressed -- handy when a shared y-scale should read
            next to a colorbar on the figure's right edge.

        Notes
        -----
        In a notebook, display the result with `self.show()` rather than
        `plt.show()`: if `self.fig` was already shown once, the inline
        backend has auto-closed and deregistered it, so a plain `plt.show()`
        call after `tidy()` silently shows nothing for it even though
        `tidy()` worked correctly. `show()` displays `self.fig` directly,
        sidestepping that.
        """
        if self.fig is None:
            self.plot()
        if ylim_by not in self._LIM_BY_OPTIONS or xlim_by not in self._LIM_BY_OPTIONS:
            raise ValueError(f"ylim_by/xlim_by must be one of {sorted(self._LIM_BY_OPTIONS)}")
        if plot_style not in self._PLOT_STYLES:
            raise ValueError(f"plot_style must be one of {sorted(str(s) for s in self._PLOT_STYLES)}")
        if y_axis_side not in self._Y_AXIS_SIDES:
            raise ValueError(f"y_axis_side must be one of {sorted(self._Y_AXIS_SIDES)}")
        if plot_style == "sleek" and "individual" in (ylim_by, xlim_by):
            warnings.warn(
                "tidy(plot_style='sleek') hides tick labels on interior axes, which implies "
                "they share a scale with the labeled edge -- pass ylim_by/xlim_by='centralized' "
                "(or 'row'/'col') too, or the hidden axes may be misleading. "
                "plot_style='normal' instead strips only the top/right spines and hides nothing.",
                stacklevel=2,
            )

        self._apply_lim_by("y", ylim_by)
        self._apply_lim_by("x", xlim_by)
        if plot_style == "sleek":
            self._apply_sleek(y_axis_side)
        elif plot_style == "normal":
            self._apply_normal()
        # Regardless of plot_style: whatever spines are visible get their
        # span clipped to the first/last tick actually drawn, instead of
        # running the full length of the axis -- a "floating" spine instead
        # of one that overshoots past the outermost labeled value.
        self._apply_floating_spines()
        # Mutating already-drawn Axes in place (spines, limits, tick labels)
        # doesn't repaint on its own in every backend (e.g. an interactive
        # widget backend that already rendered plot()'s output) -- ask for a
        # redraw rather than relying on the next unrelated draw to pick it up.
        self.fig.canvas.draw_idle()
        return self

    def _apply_floating_spines(self):
        for i, j in self._cell_labels:
            ax = self.axs[i, j]
            y_bounds = _tick_bounds(ax.get_yticks(), ax.get_ylim())
            if y_bounds is not None:
                for side in ("left", "right"):
                    if ax.spines[side].get_visible():
                        ax.spines[side].set_bounds(*y_bounds)
            x_bounds = _tick_bounds(ax.get_xticks(), ax.get_xlim())
            if x_bounds is not None:
                for side in ("bottom", "top"):
                    if ax.spines[side].get_visible():
                        ax.spines[side].set_bounds(*x_bounds)

    def _apply_lim_by(self, axis, by):
        if by == "individual":
            return
        cells = list(self._cell_labels)
        if by == "centralized":
            groups = [cells]
        elif by == "row":
            groups = {}
            for i, j in cells:
                groups.setdefault(i, []).append((i, j))
            groups = list(groups.values())
        else:  # "col"
            groups = {}
            for i, j in cells:
                groups.setdefault(j, []).append((i, j))
            groups = list(groups.values())

        get_lim = (lambda ax: ax.get_xlim()) if axis == "x" else (lambda ax: ax.get_ylim())
        set_lim = (lambda ax, lo, hi: ax.set_xlim(lo, hi)) if axis == "x" else (lambda ax, lo, hi: ax.set_ylim(lo, hi))
        for members in groups:
            lims = [get_lim(self.axs[i, j]) for i, j in members]
            lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
            for i, j in members:
                set_lim(self.axs[i, j], lo, hi)

    def _apply_sleek(self, y_axis_side="left"):
        cells = list(self._cell_labels)
        bottom_row_for_col = {}
        leftmost_col_for_row, rightmost_col_for_row = {}, {}
        for i, j in cells:
            bottom_row_for_col[j] = max(bottom_row_for_col.get(j, i), i)
            leftmost_col_for_row[i] = min(leftmost_col_for_row.get(i, j), j)
            rightmost_col_for_row[i] = max(rightmost_col_for_row.get(i, j), j)

        for i, j in cells:
            ax = self.axs[i, j]
            ax.spines["top"].set_visible(False)
            is_leftmost = j == leftmost_col_for_row[i]
            is_rightmost = j == rightmost_col_for_row[i]

            if y_axis_side == "right":
                # The row's two *outer* edges each keep a real, fully
                # labeled y-axis -- the left-most column on its left (left
                # untouched, exactly as if sleek weren't applied to it at
                # all) and the right-most column on its right (moved over
                # via tick_right()) -- so either end of a wide row can be
                # read without scanning across it. Every interior-facing
                # spine (including the right-most column's own left side)
                # is hidden; only a true middle column loses its y-axis
                # entirely.
                ax.spines["left"].set_visible(is_leftmost)
                ax.spines["right"].set_visible(is_rightmost)
                if is_rightmost:
                    ax.yaxis.tick_right()
                    ax.yaxis.set_label_position("right")
                    # A right-side label inherits the left convention's
                    # rotation=90 (reads bottom-to-top) unless told
                    # otherwise; flipped 180 degrees (270) so it reads
                    # top-to-bottom, the natural orientation once the tick
                    # numbers are also on the right.
                    ax.yaxis.label.set_rotation(270)
                    ax.yaxis.label.set_verticalalignment("bottom")
                elif not is_leftmost:
                    ax.set_ylabel("")
                    ax.tick_params(axis="y", length=0, labelleft=False, labelright=False)
            else:
                # Unchanged from before: a right spine never appears in
                # 'left' mode, only the kept left-most column gets real
                # ticks/label.
                ax.spines["right"].set_visible(False)
                if not is_leftmost:
                    ax.set_ylabel("")
                    ax.tick_params(axis="y", length=0, labelleft=False)
            if i != bottom_row_for_col[j]:
                ax.set_xlabel("")
                ax.tick_params(axis="x", length=0, labelbottom=False)

    def _apply_normal(self):
        """plot_style='normal': cosmetic top/right spine removal only --
        every axis keeps its own left spine, ticks, and labels intact, so
        there's nothing here that could mislead regardless of ylim_by/
        xlim_by (unlike plot_style='sleek', which assumes a shared scale)."""
        for i, j in self._cell_labels:
            ax = self.axs[i, j]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)


def _field(output, name):
    """A trajectory field off a `Sweep` `Output` -- the one piece of data
    access that's genuinely specific to `SweepPlot` (an `OverviewPlotBase`
    subclass with a different data source would have its own equivalent)."""
    if name == "time":
        return output.time
    if name in output.diagnostic_variables:
        return output.diagnostic_variables[name]
    return output.state_variables[name]


class SweepPlot(OverviewPlotBase):
    """Spec-driven visualization of a Sweep: `.wireframe()` then `.plot()`.

    See `OverviewPlotBase` for the grid/tidy/show machinery this builds on;
    documented here are only the pieces specific to plotting a `Sweep`.

    Parameters
    ----------
    sweep : Sweep
    subplot_groupby, hue, hue_type, kind, figsize_per_cell, gridspec_kwargs,
    plot_kwargs
        See `OverviewPlotBase`. `hue`/`subplot_groupby` are resolved against
        `sweep.catalog`'s columns.
    x, y : str
        A run's Output field: ``"time"``, a diagnostic variable, or a state
        variable name on the model, resolved per-run from each combination's
        Output.

    Examples
    --------
    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    import climatecritters as cc
    from climatecritters.model_critters.stommel import Stommel
    from climatecritters.utils.plotting_utils import SweepPlot

    IC_SET = np.round(np.linspace(-0.25, 1.25, 11), 2)
    sweep = cc.Sweep(
        Stommel,
        sweep={"E": [0.2, 0.25, 0.3]},
        t_span=(0, 80),
        y0=[[1.0, float(ic)] for ic in IC_SET],
        base_kwargs={"lambda_T": 5.0, "lambda_S": 0.2},
    )
    sweep.submit()

    sp = SweepPlot(sweep, subplot_groupby={"subplot_var": "E", "wrap": 3},
                    x="time", y="q", hue="y0", figsize_per_cell=(3.2, 2.8))
    sp.plot()
    sp.tidy(ylim_by="centralized", xlim_by="centralized", plot_style="sleek")
    plt.savefig('docs/reference/figures/SweepPlot_example.png',
                dpi=150, bbox_inches='tight')
    ```
    """

    def __init__(self, sweep, subplot_groupby, x, y, hue=None, hue_type=None, kind="line",
                 figsize_per_cell=(3.5, 3), gridspec_kwargs=None, plot_kwargs=None):
        self.sweep = sweep
        self.x = x
        self.y = y
        self._state_var_names = None
        super().__init__(subplot_groupby, hue=hue, hue_type=hue_type, kind=kind,
                          figsize_per_cell=figsize_per_cell, gridspec_kwargs=gridspec_kwargs,
                          plot_kwargs=plot_kwargs)
        self._resolve()  # validate eagerly at construction too, not just in wireframe()

    def _frame(self):
        return self.sweep.catalog

    def _validate(self):
        probe = self.sweep.spec.model_cls(**self.sweep.spec.base_kwargs)
        self._state_var_names = list(probe.state_variables_names)
        traj_names = {"time", *probe.diagnostic_variables, *self._state_var_names}
        for name in (self.x, self.y):
            if name not in traj_names:
                raise ValueError(
                    f"'{name}' is not a trajectory field. Valid: {sorted(traj_names)}"
                )

    def _extra_title(self, label, sub_frame):
        # The status breakdown (pending/done/error) is specific to a Sweep's
        # catalog -- a different OverviewPlotBase subclass's frame wouldn't
        # necessarily have a 'status' column at all.
        status_counts = sub_frame["status"].value_counts()
        return ", ".join(f"{count} {status}" for status, count in status_counts.items())

    def _legend_title(self, varying):
        # Simplify a tuple-valued hue's label (e.g. a swept y0=(1.0, S0)
        # with T0 fixed) to the real state-variable name of the position
        # that actually varies, instead of the bare "y0" axis key.
        if self.hue == "y0" and varying and len(varying) == 1 and self._state_var_names:
            return self._state_var_names[varying[0]]
        return self.hue

    def plot(self) -> "SweepPlot":
        """Fill the wireframe's axs with data (building one first if needed).

        Calling this again re-fills the same axs in place (clearing each
        first) -- e.g. after editing `plot_kwargs`, `hue`, or `kind`. Change
        `subplot_groupby` and call `wireframe()` instead to relayout.
        """
        if self.fig is None:
            self.wireframe()

        hue_mode, palette, varying, cmap, norm, palette_overridden = self._resolve_hue_palette()
        plot_fn = _PLOT_FNS[self.kind]
        self._clear_legend()

        for (i, j), label in self._cell_labels.items():
            ax = self.axs[i, j]
            ax.clear()
            ax.set_title(self._title_for(label), fontsize=9)
            sub_catalog = self.sweep.catalog[self._cell_mask(label)]
            results = self.sweep.get(list(sub_catalog["run_id"]))

            if hue_mode == "continuous":
                # seaborn's own numeric hue_norm can't map a tuple-valued
                # column (y0) anyway, so bypass its hue machinery entirely:
                # one call per run, each with its own fixed, directly
                # computed color.
                call_kwargs = {k: v for k, v in self.plot_kwargs.items() if k not in ("palette", "legend")}
                for run_id, output in results.items():
                    row = sub_catalog.loc[sub_catalog["run_id"] == run_id].iloc[0]
                    color = cmap(norm(_hue_scalar(row[self.hue], varying)))
                    d = {self.x: _field(output, self.x), self.y: _field(output, self.y)}
                    plot_fn(ax=ax, data=pd.DataFrame(d), x=self.x, y=self.y, color=color, **call_kwargs)
                continue

            rows = []
            for run_id, output in results.items():
                row = sub_catalog.loc[sub_catalog["run_id"] == run_id].iloc[0]
                x_series = _field(output, self.x)
                d = {self.x: x_series, self.y: _field(output, self.y)}
                if self.hue:
                    # row[self.hue] may itself be a tuple (e.g. a swept y0) --
                    # broadcast explicitly rather than let pandas try to treat
                    # it as array-like data of mismatched length.
                    d[self.hue] = [row[self.hue]] * len(x_series)
                rows.append(pd.DataFrame(d))
            data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=[self.x, self.y])

            if self.hue:
                call_kwargs = dict(self.plot_kwargs)
                if not palette_overridden:
                    call_kwargs["palette"] = palette  # replace, not setdefault -- may still hold a raw Colormap
                    call_kwargs.setdefault("legend", False)
                plot_fn(ax=ax, data=data, x=self.x, y=self.y, hue=self.hue, **call_kwargs)
            else:
                plot_fn(ax=ax, data=data, x=self.x, y=self.y, **self.plot_kwargs)

        self._build_legend(hue_mode, palette, varying, cmap, norm)
        return self


def plot_solvers(solvers, forcing_func, params, time_ranges=None, sampling_res=1, plot_solver_time=True, labels=None):
    n_solvers = len(solvers)
    fig, ax = plt.subplots(n_solvers + 1, 1, sharex=True, figsize=(10, 8))

    # If no custom time ranges are given, use the solver's time range
    if time_ranges is None:
        time_ranges = [np.arange(solver.solution.t[0], solver.solution.t[-1], sampling_res) for solver in solvers]

    # Plot forcing functions
    for i, solver in enumerate(solvers):
        label = labels[i] if labels and i < len(labels) else f'Solver {i + 1}'

        if plot_solver_time:
            time = solver.solution.t
            forcing = forcing_func(time, *params)
            ax[0].plot(time, forcing, label=f'{label} (solver time)')

        if time_ranges[i] is not None:
            forcing = forcing_func(time_ranges[i], *params)
            ax[0].plot(time_ranges[i], forcing, label=f'{label} (custom time)', linestyle='--')

    ax[0].set_ylabel('Forcing')
    ax[0].legend()

    # Plot each solver's solution
    for i, solver in enumerate(solvers):
        if plot_solver_time:
            ax[i + 1].plot(solver.solution.t, solver.solution.y[0], label=f'{label} (solver time)', marker='o',
                           markersize=2)

        if time_ranges[i] is not None:
            sol_interp = np.interp(time_ranges[i], solver.solution.t, solver.solution.y[0])
            ax[i + 1].plot(time_ranges[i], sol_interp, label=f'{label} (custom time)', linestyle='--')

        ax[i + 1].set_ylabel(f'{label} Ice Volume')
        ax[i + 1].legend()

    ax[-1].set_xlabel('Time (kyr)')
    plt.tight_layout()
    plt.show()
