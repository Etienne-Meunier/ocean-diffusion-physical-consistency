"""Figure 6 (fig:state): ocean state and water masses of the training data (top row), of the increasing density
constraint (eta = 30, middle) and of the T,S mean constraint (bottom), averaged over the 16 states of each setting.

Columns:
- sea surface temperature, mean over the states;
- profile clusters (paper Appendix tech:clustering-profiles, `ocean.ProfileClusters`): k-means of the full (T, S)
  profile of each water column, fitted on the columns of the first N_FIT data states, numbered by increasing surface
  sigma_0 of their centre; map of the most frequent cluster of each column over the states;
- the cluster centres (dashed) and the mean profile of the columns of each cluster (solid, the states weighted by
  their number of columns in the cluster) in the (S, T) plane, with sigma_0 isopycnals;
- T-S diagram: fraction of the ocean volume (e1t e2t e3t_0) in each (T, S) bin (`ocean.ts_volume_histograms`), mean
  over the states, log scale, separately for the re-entrant channel (65°S to 45°S, yellow-brown) and the rest of the
  basin (greys), each normalised by its own volume.

Reads: optimal/data, optimal/<PAPER_DENSITY_RUN>, optimal/zero_mean_border0.
Writes: fig06_state.pdf.
"""
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

import loading
import ocean
from plotting import NAMES, SIGMA_LEVELS, map_projection, panel_letter, save, setup_map

SOURCES = [loading.DATA, loading.DENSITY, loading.TS_MEAN]
N_FIT = 8
CHUNK = 25  # states processed at once
SST_LEVELS = np.linspace(0, 27, 28)
TS_T_EDGES = np.arange(-3., 32.01, 0.5)    # [°C]
TS_S_EDGES = np.arange(32., 38.001, 0.05)  # [g kg-1]
TS_LOG_RANGE = (-6., -1.)
TS_RANGE = {'S': (33.5, 37.5), 'T': (-2., 28.)}
CLUSTER_COLORS = ['#d7301f', '#fc8d59', '#4daf4a', '#377eb8', '#6a3d9a']
COLUMNS = ['SST', 'profile clusters', 'clusters in T–S', 'T–S diagram']


def fields(x):
    """T and S (numpy (member, z, y, x), NaN on land) of the normalised states x."""
    ds = loading.to_dataset(x)
    return {f: ds[f].values for f in ocean.FIELDS}


def batch_state(x, clusters, grid):
    """Mean state of the normalised states x: {'sst': (y, x), 'cluster': most frequent cluster (y, x), 'T', 'S': mean
    profile of the columns of each cluster (N_CLUSTERS, z - 1), 'ts': volume fraction per (T, S) bin of the channel and
    of the rest of the basin (2, nT, nS)}; NaN on land."""
    tmask = grid.tmask()
    channel = tmask & ((grid.mask.gphit >= ocean.CHANNEL[0]) & (grid.mask.gphit <= ocean.CHANNEL[1])).values[None]
    volume = ocean.cell_volume(grid).values
    sst, counts, ts, profile_sum, profile_weight = 0., 0., 0., 0., 0.
    for i in range(0, len(x), CHUNK):
        f = fields(x[i:i + CHUNK])
        sst = sst + f['toce'][:, 0].sum(axis=0)
        labels = clusters.labels(f)
        counts = counts + np.stack([(labels == k + 1).sum(axis=0) for k in range(ocean.N_CLUSTERS)])
        means, columns = clusters.mean_profiles(f, labels)
        w = np.where(np.isfinite(means), columns[:, :, None, None], 0)
        profile_sum = profile_sum + (np.nan_to_num(means) * w).sum(axis=0)
        profile_weight = profile_weight + w.sum(axis=0)
        ts = ts + np.stack([ocean.ts_volume_histograms(f, channel, volume, TS_T_EDGES, TS_S_EDGES),
                            ocean.ts_volume_histograms(f, tmask & ~channel, volume, TS_T_EDGES, TS_S_EDGES)],
                           axis=1).sum(axis=0)
    profiles = np.where(profile_weight > 0, profile_sum / np.maximum(profile_weight, 1), np.nan)
    return {'sst': np.where(tmask[0], sst / len(x), np.nan),
            'cluster': np.where(tmask[0], counts.argmax(axis=0) + 1., np.nan),
            'T': profiles[:, 0], 'S': profiles[:, 1], 'ts': ts / len(x)}


def compute():
    """Fit the profile clusters on the first N_FIT data states and compute the mean state of every source:
    {'centres': (N_CLUSTERS, 2 z), 'states': {source: `batch_state`}}."""
    grid = loading.grid_1deg()
    clusters = ocean.ProfileClusters(fields(loading.load_run(loading.DATA)[:N_FIT]), grid.tmask())
    return {'centres': clusters.centres,
            'states': {s: batch_state(loading.load_run(s), clusters, grid) for s in SOURCES}}


def bottom_colorbar(fig, ax, mappable, label, offset, **kwargs):
    """Horizontal colour bar of the width of `ax`, its top `offset` [inch] below `ax` (positions read after a draw)."""
    p, height = ax.get_position(), fig.get_size_inches()[1]
    cbar = fig.colorbar(mappable, cax=fig.add_axes([p.x0, p.y0 - (offset + 0.1) / height, p.width, 0.1 / height]),
                        orientation='horizontal', **kwargs)
    cbar.set_label(label, fontsize=7)
    cbar.ax.tick_params(labelsize=6.5)


def plot(computed):
    """One row per source of SOURCES, the four COLUMNS."""
    grid = loading.grid_1deg()
    states, nz = computed['states'], grid.mask.sizes['z_c']
    lon, lat = grid.mask.glamt.values - 60, grid.mask.gphit.values
    centres = {'T': computed['centres'][:, :nz - 1], 'S': computed['centres'][:, nz:2 * nz - 1]}
    s_grid, t_grid = np.meshgrid(np.linspace(*TS_RANGE['S'], 200), np.linspace(*TS_RANGE['T'], 200))
    sigma_grid = ocean.sigma0(t_grid, s_grid)

    def isopycnals(ax):
        """Labelled sigma_0 isopycnals on (S, T) axes."""
        cs = ax.contour(s_grid, t_grid, sigma_grid, levels=SIGMA_LEVELS, colors='#999', linewidths=0.6)
        ax.clabel(cs, cs.levels[::2], fontsize=5, colors='#777')

    nrows, ncols = len(SOURCES), len(COLUMNS)
    fig = plt.figure(figsize=(7.5, 2.3 * nrows))
    gs = fig.add_gridspec(nrows, ncols, width_ratios=[1, 1, 1.5, 1.5], hspace=0.3, wspace=0.45)
    axs = np.empty((nrows, ncols), object)
    for i, s in enumerate(SOURCES):
        state = states[s]
        axs[i, 0], axs[i, 1] = (fig.add_subplot(gs[i, j], projection=map_projection()) for j in range(2))
        axs[i, 2], axs[i, 3] = (fig.add_subplot(gs[i, j]) for j in range(2, 4))
        cf = axs[i, 0].contourf(lon, lat, state['sst'], levels=SST_LEVELS, cmap='cmo.thermal', extend='both',
                                transform=ccrs.PlateCarree())
        cl = axs[i, 1].pcolormesh(lon, lat, state['cluster'], cmap=ListedColormap(CLUSTER_COLORS),
                                  norm=BoundaryNorm(np.arange(0.5, ocean.N_CLUSTERS + 1), ocean.N_CLUSTERS),
                                  shading='nearest', rasterized=True, transform=ccrs.PlateCarree())
        for j in range(2):
            setup_map(axs[i, j], j == 0)

        ax = axs[i, 2]
        isopycnals(ax)
        for k in range(ocean.N_CLUSTERS):
            ax.plot(centres['S'][k], centres['T'][k], '--o', color=CLUSTER_COLORS[k], linewidth=1, markersize=1.5)
            ax.plot(state['S'][k], state['T'][k], '-o', color=CLUSTER_COLORS[k], linewidth=1.5, markersize=2)
        ax.set_xlim(centres['S'].min() - 0.15, centres['S'].max() + 0.15)
        ax.set_ylim(centres['T'].min() - 1, centres['T'].max() + 1)

        ax = axs[i, 3]
        for r, cmap, alpha in [(1, 'Greys', 1.), (0, 'cmo.solar_r', 0.8)]:
            h = np.ma.masked_less_equal(state['ts'][r], 0)
            ax.pcolormesh(TS_S_EDGES, TS_T_EDGES, np.ma.log10(h), cmap=cmap, vmin=TS_LOG_RANGE[0], vmax=TS_LOG_RANGE[1],
                          alpha=alpha, rasterized=True)
        isopycnals(ax)
        ax.set_xlim(TS_RANGE['S'])
        ax.set_ylim(TS_RANGE['T'])
        for j in range(2, 4):
            axs[i, j].set_ylabel('T [°C]')
            axs[i, j].tick_params(labelsize=7)
        for j, column in enumerate(COLUMNS):
            axs[i, j].set_title(f'{panel_letter(i * ncols + j)}) {column}')
        axs[i, 0].text(-0.45, 0.5, NAMES[s], transform=axs[i, 0].transAxes, rotation=90, ha='center', va='center',
                       fontsize=8)
    for j in range(2, 4):
        axs[-1, j].set_xlabel(r'S [g kg$^{-1}$]')

    fig.canvas.draw()
    bottom_colorbar(fig, axs[-1, 0], cf, 'SST [°C]', 0.1, ticks=SST_LEVELS[::9])
    bottom_colorbar(fig, axs[-1, 1], cl, r'cluster, by increasing $\sigma_0$', 0.1,
                    ticks=np.arange(1, ocean.N_CLUSTERS + 1))
    p, height = axs[-1, 2].get_position(), fig.get_size_inches()[1]
    fig.legend([Line2D([], [], color='k', linestyle='--', marker='o', markersize=1.5, linewidth=1),
                Line2D([], [], color='k', marker='o', markersize=2, linewidth=1.5)],
               ['k-means centre (data)', 'mean profile of the cluster'], loc='upper center', fontsize=7, frameon=False,
               bbox_to_anchor=(p.x0 + p.width / 2, p.y0 - 0.3 / height))
    return fig


def main():
    """Compute, plot and save the figure."""
    sources = [loading.data_dir()] + [loading.run_dir(s) for s in SOURCES[1:]]
    save(plot(compute()), 'fig06_state.pdf', sources, dpi=200)


if __name__ == '__main__':
    main()
