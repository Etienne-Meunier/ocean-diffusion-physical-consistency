"""Figure C1 (fig:ts_histograms): T-S histograms of the ocean cells of the training states and of the states of the
eta sweep of the increasing density constraint (eta = 0: the boundary projection alone, optimal/none_border0).

Each panel: fraction of the ocean cells (each cell counted once, as in the sliced W_1 of Figure 3) of the pooled states
of a run in each of the N_TS_BINS x N_TS_BINS (T, S) bins (`ocean.ts_histogram`), logarithmic colour scale, empty bins
white. The bins span the TS_QUANTILES range of the (T, S) values pooled over the data and every run of the sweep. Red
contours: the smallest regions of the data histogram that hold DATA_LEVELS of its cells (solid, dashed, dotted); grey:
sigma_0 isopycnals. The title gives the sliced W_1 of the run to the data (`ocean.sliced_wasserstein`, mean over the
states).

Reads: optimal/data, optimal/none_border0, the eta sweep <PAPER_SWEEP>/<constraint>_<eta>.
Writes: figC1_ts_histograms.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import loading
import ocean
from plotting import NAMES, panel_letter, save

N_TS_BINS = 120
TS_QUANTILES = (0.001, 0.999)
DATA_LEVELS = (0.5, 0.9, 0.99)
TS_ETAS = [0, 10, 30, 100, 300]
NCOLS = 3
VMIN = 1e-6
CMAP = 'Blues'
DATA_COLOR = 'C3'


def compute():
    """Histograms of the data and of the TS_ETAS runs, and their W_1: {'hists': {'data' | eta: (t, s)}, 'w1': {eta:
    (member,)}, 't_edges', 's_edges'}."""
    grid = loading.grid_1deg()
    runs = {0.: loading.load_run(loading.BORDER)} | {eta: loading.load_states(folder)
                                                     for eta, folder in loading.sweep_dirs().items()}
    ts_data = ocean.ocean_ts(loading.to_dataset(loading.load_run(loading.DATA)), grid)
    ts_runs = {eta: ocean.ocean_ts(loading.to_dataset(x), grid) for eta, x in runs.items()}
    pooled = np.concatenate([ts_data.reshape(-1, 2)] + [ts.reshape(-1, 2) for ts in ts_runs.values()])
    (t_min, s_min), (t_max, s_max) = np.quantile(pooled, TS_QUANTILES, axis=0)
    t_edges, s_edges = np.linspace(t_min, t_max, N_TS_BINS + 1), np.linspace(s_min, s_max, N_TS_BINS + 1)
    w1 = ocean.sliced_wasserstein(ts_data)
    shown = {eta: ts for eta, ts in ts_runs.items() if eta in TS_ETAS}
    return {'hists': {'data': ocean.ts_histogram(ts_data, t_edges, s_edges)}
                     | {eta: ocean.ts_histogram(ts, t_edges, s_edges) for eta, ts in shown.items()},
            'w1': {eta: w1(ts) for eta, ts in shown.items()}, 't_edges': t_edges, 's_edges': s_edges}


def mass_levels(h, fractions):
    """Thresholds of the histogram `h` above which its bins hold each of `fractions` of its mass, increasing."""
    values = np.sort(h.ravel())[::-1]
    cumulative = np.cumsum(values) / values.sum()
    return sorted({values[min(np.searchsorted(cumulative, f), len(values) - 1)] for f in fractions})


def plot(computed):
    """The data panel, then one panel per eta, on NCOLS columns."""
    hists, t_edges, s_edges = computed['hists'], computed['t_edges'], computed['s_edges']
    keys = list(hists)
    t_c, s_c = (t_edges[1:] + t_edges[:-1]) / 2, (s_edges[1:] + s_edges[:-1]) / 2
    levels = mass_levels(hists['data'], DATA_LEVELS)
    norm = LogNorm(VMIN, max(hists[k].max() for k in keys))
    S, T = np.meshgrid(s_c, t_c)
    sigma = ocean.sigma0(T, S)
    isopycnals = np.arange(np.ceil(np.nanmin(sigma)), np.nanmax(sigma), 1.)
    nrows = -(-len(keys) // NCOLS)
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(2.6 * NCOLS, 2.5 * nrows), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw={'wspace': 0.06, 'hspace': 0.25})
    for i, (ax, key) in enumerate(zip(axes.flat, keys)):
        h = hists[key]
        mesh = ax.pcolormesh(s_edges, t_edges, np.where(h > 0, h, np.nan), cmap=CMAP, norm=norm, rasterized=True)
        cs = ax.contour(S, T, sigma, levels=isopycnals, colors='0.6', linewidths=0.4)
        ax.clabel(cs, fmt='%g', fontsize=5.5, inline_spacing=1)
        ax.contour(s_c, t_c, hists['data'], levels=levels, colors=DATA_COLOR, linewidths=0.8,
                   linestyles=['dotted', 'dashed', 'solid'][-len(levels):])
        if key == 'data':
            title = NAMES[loading.DATA]
        else:
            title = ('No constraint' if key == 0 else rf'$\eta = {key:g}$') + \
                    rf', $W_1$ = {np.mean(computed["w1"][key]):.3f}'
        ax.set_title(f'{panel_letter(i)}) {title}', loc='left')
        ax.tick_params(direction='out', length=2.5)
        if i % NCOLS == 0:
            ax.set_ylabel('T [°C]')
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for i, ax in enumerate(axes.flat[:len(keys)]):
        if i + NCOLS >= len(keys):
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel(r'S [g kg$^{-1}$]')
    cb = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02, extend='min')
    cb.set_label('fraction of the ocean cells per bin')
    handles = [plt.Line2D([], [], color=DATA_COLOR, linewidth=0.8, linestyle=ls, label=f'{f:.0%}')
               for f, ls in zip(DATA_LEVELS, ['solid', 'dashed', 'dotted'])]
    fig.legend(handles=handles, title=f'{NAMES[loading.DATA]} contours', loc='upper right', bbox_to_anchor=(0.9, 1.02),
               ncol=len(handles), frameon=False, fontsize=7, title_fontsize=7)
    return fig


def main():
    """Compute, plot and save the figure."""
    sources = [loading.data_dir(), loading.run_dir(loading.BORDER), *loading.sweep_dirs().values()]
    save(plot(compute()), 'figC1_ts_histograms.pdf', sources)


if __name__ == '__main__':
    main()
