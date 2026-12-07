"""Figure 1 (fig:fields_unconstrained): one training state (Data) against one state generated without constraint.

Four PDFs, each a pair of maps (data left, generated right): temperature at the level nearest to 5 m, salinity at the
level nearest to 136 m, and the level clusters of (T, S) at these two levels. The level clusters (paper Appendix
tech:clustering, `ocean.LevelClusters`) are a k-means of the (T, S) anomalies to the basin mean of the level,
fitted on the N_FIT training states of the data run, numbered by increasing sigma_0 of their centre.

Reads: optimal/data (16 training states), optimal/none.
Writes: fig01_fields_{T_5m,S_136m,clusters_5m,clusters_136m}.pdf.
"""
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

import loading
import ocean
from plotting import map_projection, save, setup_map

SOURCES = [loading.DATA, loading.NONE]
MEMBER = 0
PANELS = [('toce', 5.), ('soce', 136.)]  # (field, depth [m]); the nearest level is used
N_FIT = 16
STYLE = {'toce': dict(levels=np.linspace(0, 27, 28), cmap='cmo.thermal', label='conservative temperature [°C]'),
         'soce': dict(levels=np.linspace(32.2, 36.8, 24), cmap='cmo.haline', label=r'absolute salinity [g kg$^{-1}$]')}
LEVEL_COLORS = ['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4']


def anomalies(ds, grid):
    """Anomalies of T and S of `ds` to their basin mean on each level ({field: (member, z, y, x)}, NaN on land) and
    these means ({field: (member, z)})."""
    means = {f: ocean.basin_mean(ds[f], grid) for f in ocean.FIELDS}
    return {f: (ds[f] - means[f]).values for f in ocean.FIELDS}, {f: means[f].values for f in ocean.FIELDS}


def compute():
    """Fit the level clusters on the first N_FIT data states and label member MEMBER of each source: {'levels': level
    indices, 'depth': (z,), 'maps': {source: {field: (z, y, x)}}, 'labels': {source: (len(levels), y, x)}}."""
    grid = loading.grid_1deg()
    depth = grid.depth()
    levels = [int(np.abs(depth - d).argmin()) for _, d in PANELS]
    states = {s: loading.to_dataset(loading.load_run(s)[MEMBER:MEMBER + 1]) for s in SOURCES}
    fit, fit_means = anomalies(loading.to_dataset(loading.load_run(loading.DATA)[:N_FIT]), grid)
    clusters = ocean.LevelClusters(fit, grid.tmask(), levels, {f: m.mean(axis=0) for f, m in fit_means.items()})
    labels = {s: clusters.labels({f: a[:, levels] for f, a in anomalies(states[s], grid)[0].items()})[0]
              for s in SOURCES}
    return {'levels': levels, 'depth': depth, 'labels': labels,
            'maps': {s: {f: states[s][f].values[0] for f in ocean.FIELDS} for s in SOURCES}}


def plot(computed):
    """The four map pairs of `computed`: {name: figure}."""
    grid = loading.grid_1deg()
    levels, depth, labels = computed['levels'], computed['depth'], computed['labels']
    lon, lat = grid.mask.glamt.values - 60, grid.mask.gphit.values
    k = ocean.N_CLUSTERS
    cluster_cmap, cluster_norm = ListedColormap(LEVEL_COLORS[:k]), BoundaryNorm(np.arange(0.5, k + 1), k)

    def pair_figure():
        """Figure with one map per source side by side, and its axes."""
        fig, axs = plt.subplots(1, len(SOURCES), figsize=(1.75 * len(SOURCES), 2.6),
                                subplot_kw={'projection': map_projection()}, gridspec_kw={'wspace': 0.05})
        for s, ax in enumerate(axs):
            setup_map(ax, s == 0)
        return fig, axs

    figs = {}
    for p, (f, _) in enumerate(PANELS):
        kz = levels[p]
        fig, axs = pair_figure()
        for ax, source in zip(axs, SOURCES):
            cf = ax.contourf(lon, lat, computed['maps'][source][f][kz], levels=STYLE[f]['levels'],
                             cmap=STYLE[f]['cmap'], extend='both', transform=ccrs.PlateCarree())
        cbar = fig.colorbar(cf, ax=axs, orientation='horizontal', fraction=0.05, pad=0.04, aspect=30)
        cbar.set_label(f'{STYLE[f]["label"]} at {depth[kz]:.0f} m')
        cbar.set_ticks(STYLE[f]['levels'][::len(STYLE[f]['levels']) // 5])
        figs[f'{f[0].upper()}_{depth[kz]:.0f}m'] = fig

        fig, axs = pair_figure()
        for ax, source in zip(axs, SOURCES):
            ax.pcolormesh(lon, lat, np.where(labels[source][p] > 0, labels[source][p], np.nan), cmap=cluster_cmap,
                          norm=cluster_norm, shading='nearest', rasterized=True, transform=ccrs.PlateCarree())
        figs[f'clusters_{depth[kz]:.0f}m'] = fig
    return figs


def main():
    """Compute, plot and save the four PDFs."""
    for name, fig in plot(compute()).items():
        save(fig, f'fig01_fields_{name}.pdf', sources=[loading.data_dir(), loading.run_dir(loading.NONE)])


if __name__ == '__main__':
    main()
