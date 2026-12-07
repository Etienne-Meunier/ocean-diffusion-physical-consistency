"""Figure 7 (fig:drift_spatial): drift of the generated states during the first ten days of their integration by
the 1/4° NEMO model (experiment daily_2m_minimal: two months started from the selected member of each setting).

At every water column, the temperature RMSE over depth to the initial state (the 1/4° restart), weighted by the
layer thicknesses e3t of each daily output, averaged over the first FIRST_DAYS daily outputs (`ocean.column_drift`),
in °C; its area-weighted domain mean (`xgcm.Grid.average` over X and Y) is given in the title. Logarithmic colour
scales, one per group of SCALE_GROUPS (data, no constraint, constrained), each spanning the PERCENTILES of the ocean
values of its maps.

Reads: aposteriori/{restart_1_4deg_minimal.nc, results_daily_2m_minimal/DINO_1d_grid_T_3D.nc} of
optimal/{data, none, <PAPER_DENSITY_RUN>, zero_mean_border0}.
Writes: fig07_drift_spatial.pdf.
"""
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import loading
import ocean
from plotting import DENSITY_SHORT, map_projection, save, setup_map

EXPERIMENT = loading.EXPERIMENT_2M
SCALE_GROUPS = {loading.DATA: 'data', loading.NONE: 'none', loading.DENSITY: 'constrained',
                loading.TS_MEAN: 'constrained'}
FIRST_DAYS = 10
PERCENTILES = (2, 98)
N_TICKS = 4


def titles():
    """Panel title of each run."""
    eta = loading.run_args(loading.DENSITY)['eta']
    return {loading.DATA: 'Data', loading.NONE: 'No constraint', loading.DENSITY: rf'{DENSITY_SHORT}, $\eta = {eta:g}$',
            loading.TS_MEAN: 'T,S mean constraint'}


def drift(folder, experiment, n_days=FIRST_DAYS):
    """Column drift map (y, x) [°C] of the `experiment` run in the aposteriori folder `folder` over its first `n_days`
    daily outputs, and its area-weighted domain mean."""
    grid = loading.grid_1_4deg()
    T = loading.open_outputs(folder, experiment, 'T_3D').isel(t=slice(0, n_days))
    initial = loading.open_initial_state(folder, experiment).toce
    drift_map = ocean.column_drift(T, initial, grid).compute()
    return drift_map.values, float(grid.xgrid.average(drift_map, ['X', 'Y']))


def plot_maps(maps, means, titles, groups, ncols):
    """Maps (y, x) [°C] on rows of `ncols` panels, titled with their domain mean; one logarithmic colour scale per
    group of `groups` (the group of each map), spanning the PERCENTILES of the positive values of its maps, with a
    horizontal colour bar below the panels of the group."""
    domain = loading.grid_1_4deg().domain
    lon, lat = domain.glamt.values - 60, domain.gphit.values
    nrows = -(-len(maps) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 4.2 * nrows), subplot_kw={'projection': map_projection()},
                             gridspec_kw=dict(wspace=0.15, hspace=0.3), squeeze=False)
    norms = {}
    for group in dict.fromkeys(groups):
        values = np.concatenate([m[np.isfinite(m) & (m > 0)] for m, g in zip(maps, groups) if g == group])
        norms[group] = LogNorm(*np.percentile(values, PERCENTILES))
    meshes = {}
    for i, (ax, m, mean, title, group) in enumerate(zip(axes.flat, maps, means, titles, groups)):
        meshes[group] = ax.pcolormesh(lon, lat, m, cmap='cmo.balance', norm=norms[group], shading='nearest',
                                      rasterized=True, transform=ccrs.PlateCarree())
        setup_map(ax, i % ncols == 0)
        ax.set_title(f'{title}\ndomain mean {mean:.2g} °C', loc='left')
    for ax in axes.flat[len(maps):]:
        ax.set_visible(False)
    height = fig.get_size_inches()[1]
    for group, mesh in meshes.items():
        group_axes = [ax for ax, g in zip(axes.flat, groups) if g == group]
        for ax in group_axes:
            ax.apply_aspect()  # cartopy shrinks the axes to the map aspect only when drawn
        boxes = [ax.get_position() for ax in group_axes]
        x0, x1, y0 = min(b.x0 for b in boxes), max(b.x1 for b in boxes), min(b.y0 for b in boxes)
        cax = fig.add_axes([x0 + 0.05 * (x1 - x0), y0 - 0.25 / height, 0.9 * (x1 - x0), 0.08 / height])
        ticks = np.geomspace(norms[group].vmin, norms[group].vmax, N_TICKS)
        cb = fig.colorbar(mesh, cax=cax, orientation='horizontal', extend='both', ticks=ticks)
        cb.ax.minorticks_off()
        cb.ax.set_xticklabels([f'{t:.2g}' for t in ticks])
    return fig


def compute():
    """Drift map and domain mean of every run: {'folders', 'maps': {run: (y, x)}, 'means': {run: float}}."""
    folders = loading.collected_runs(list(SCALE_GROUPS), EXPERIMENT, outputs=('T_3D',))
    maps, means = {}, {}
    for name, folder in folders.items():
        maps[name], means[name] = drift(folder, EXPERIMENT)
        print(f'{name}: {folder}, domain mean drift {means[name]:.3f} °C')
    return {'folders': folders, 'maps': maps, 'means': means}


def main():
    """Compute, plot and save the figure."""
    computed = compute()
    maps, names = computed['maps'], titles()
    fig = plot_maps(list(maps.values()), list(computed['means'].values()), [names[m] for m in maps],
                    [SCALE_GROUPS[m] for m in maps], len(maps))
    save(fig, 'fig07_drift_spatial.pdf', list(computed['folders'].values()), dpi=200)


if __name__ == '__main__':
    main()
