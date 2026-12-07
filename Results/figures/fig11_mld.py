"""Figure 11 (fig:aposteriori_mld_hl): mixed layer depth during the two years of the a posteriori runs (experiment
weekly_2y_minimal), per hemisphere, for the data, no constraint, the increasing density constraint and the T,S mean
constraint.

The MLD (paper Appendix app:mld, `ocean.mixed_layer_depth`) is the depth where sigma_0 exceeds its value at 10 m by
0.03 kg m-3 (de Boyer Montégut et al. 2004), computed on every water column of the 1/4° grid from the initial restart
(time 0) and from each 7-day mean of T and S, so that each point is the MLD of a weekly mean state. Over the ocean
columns of each hemisphere with |latitude| >= 45° (T-point latitude): area-weighted (e1t e2t) mean (a, b) and
deepest value (c, d) (`ocean.hemisphere_mld`). Time in years of the 360-day calendar, at the centre of each mean.
`--all-latitudes` also writes the same figure over all the latitudes of each hemisphere (T-point latitude > 0 or < 0),
fig11_mld_all.pdf, which is not in the paper.

Reads: aposteriori/{restart_1_4deg_minimal.nc, results_weekly_2y_minimal/DINO_7d_grid_T_3D.nc} of
optimal/{data, none, zero_mean_border0, <PAPER_DENSITY_RUN>}.
Writes: fig11_mld_lat45.pdf (and fig11_mld_all.pdf with --all-latitudes).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import loading
import ocean
from plotting import COLORS, DENSITY_SHORT, NAMES, panel_letter, save

EXPERIMENT = loading.EXPERIMENT_2Y
RUNS = [loading.DATA, loading.NONE, loading.TS_MEAN, loading.DENSITY]
VARIANTS = {'polar45': 'lat45'}
EXTRA_VARIANTS = {'all': 'all'}
SIDES = {'north': 'North', 'south': 'South'}
STATS = {'mean': 'area mean MLD [m]', 'max': 'deepest MLD [m]'}
DAYS_PER_YEAR = 360


def run_series(folder):
    """Hemisphere MLD series of the EXPERIMENT run in `folder`, frame 0 the initial restart: {'days': (frames,),
    (side, variant, stat): (frames,) [m]}."""
    # The stored (float64) depths and areas, not the float32 copies of `loading.Grid`: the paper series used them.
    with xr.open_dataset(f'{loading.GRID_1_4DEG}/mesh_mask.nc') as mesh:
        mesh = mesh.isel(time_counter=0)
        tmask, depth = mesh.tmask.values.astype(bool), mesh.gdept_1d.values
        lat = np.broadcast_to(mesh.gphit.values[:, 1:2], tmask.shape[1:])
        area = (mesh.e1t * mesh.e2t).values

    def frame(t, s):
        """Hemisphere statistics of the MLD of one state T, S (z, y, x)."""
        sigma = np.where(tmask, ocean.sigma0(np.where(tmask, t, 0.), np.where(tmask, s, 0.)), np.nan)
        return ocean.hemisphere_mld(ocean.mixed_layer_depth(sigma[None], tmask, depth)[0], lat, area, tmask[0])

    initial = loading.open_initial_state(folder, EXPERIMENT)
    frames = [frame(initial.toce.values, initial.soce.values)]
    T = loading.open_outputs(folder, EXPERIMENT, 'T_3D')
    start = T.t_bounds.values[0, 0]
    days = [0.] + [(t - start).total_seconds() / 86400 for t in T.t.values]
    for i in range(T.sizes['t']):
        frames.append(frame(T.toce.isel(t=i).values, T.soce.isel(t=i).values))
    return {'days': np.array(days)} | {key: np.array([f[key] for f in frames]) for key in frames[0]}


def compute():
    """Hemisphere MLD series of the collected runs: {'folders', 'series': {run: `run_series`}}."""
    folders = loading.collected_runs(RUNS, EXPERIMENT, outputs=('T_3D',))
    series = {}
    for name, folder in folders.items():
        series[name] = run_series(folder)
        print(f'{name}: {folder}, {len(series[name]["days"])} frames up to day {series[name]["days"][-1]:g}')
    return {'folders': folders, 'series': series}


def plot(series, variant):
    """2 x 2 panels of the `variant` series: columns SIDES, rows STATS, one line per run, legend below."""
    labels = NAMES | {loading.DENSITY: DENSITY_SHORT}
    fig, axes = plt.subplots(len(STATS), len(SIDES), figsize=(7, 4.4), sharex=True,
                             gridspec_kw=dict(wspace=0.25, hspace=0.25))
    end = max(s['days'][-1] for s in series.values()) / DAYS_PER_YEAR
    for i, (stat, ylabel) in enumerate(STATS.items()):
        for j, (side, title) in enumerate(SIDES.items()):
            ax = axes[i, j]
            for name, s in series.items():
                ax.plot(s['days'] / DAYS_PER_YEAR, s[side, variant, stat], color=COLORS[name], linewidth=1.2,
                        label=labels[name])
            ax.set_title(f'{panel_letter(i * len(SIDES) + j)}) {title}', loc='left')
            ax.set_xlim(0, end)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(STATS) - 1:
                ax.set_xlabel('time [years]')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=len(names), frameon=False, bbox_to_anchor=(0.5, -0.04))
    return fig


def main():
    """Compute, plot and save the VARIANTS, and the EXTRA_VARIANTS with --all-latitudes."""
    variants = VARIANTS | (EXTRA_VARIANTS if '--all-latitudes' in sys.argv[1:] else {})
    computed = compute()
    for variant, suffix in variants.items():
        save(plot(computed['series'], variant), f'fig11_mld_{suffix}.pdf', list(computed['folders'].values()))


if __name__ == '__main__':
    main()
