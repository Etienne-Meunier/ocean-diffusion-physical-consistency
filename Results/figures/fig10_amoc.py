"""Figure 10 (fig:aposteriori_amoc): depth-space meridional overturning stream function of the a posteriori runs,
averaged over the second month of the two-month runs (top, experiment daily_2m_minimal: the 30 last daily means) and
over the second year of the two-year runs (bottom, experiment weekly_2y_minimal: the weekly means ending on days 364 to
714), for the data, no constraint, the increasing density constraint and the T,S mean constraint.

psi(y, z) = sum_{k' <= k} sum_i <v e3v> e1v (`ocean.overturning`) [Sv], from the XIOS time means of v e3v, on the
nominal level depths gdept_1d (DINO uses s-coordinates: below ~1000 m the actual depth of a level is shallower where
the bottom is shallower). The latitudes south of 45°S (the re-entrant channel) are left out. Colour scale: symmetric,
its half range the PSI_PERCENTILE percentile of |psi| over the panels, rounded up to PSI_STEP; contours every PSI_STEP,
zero left out.

Reads: aposteriori/results_<experiment>/DINO_*_grid_V_3D.nc of optimal/{data, none, <PAPER_DENSITY_RUN>,
zero_mean_border0}.
Writes: fig10_amoc_2m.pdf, fig10_amoc_2y.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

import loading
import ocean
from plotting import NAMES, depth_axis, panel_letter, save, stretch

RUNS = [loading.DATA, loading.NONE, loading.DENSITY, loading.TS_MEAN]
EXPERIMENTS = {'2m': (loading.EXPERIMENT_2M, 1 / 12), '2y': (loading.EXPERIMENT_2Y, 1.)}  # (experiment, years averaged)
DAYS_PER_YEAR = 360
PSI_PERCENTILE = 99
PSI_STEP = 4.            # [Sv]
DEPTH_MAX, DEPTH_TICKS = 4000, (0, 100, 250, 500, 1000, 2000, 3000, 4000)
LAT_MIN = ocean.CHANNEL[1]


def last_outputs(V, years):
    """Number of outputs of `V` whose time lies within the last `years` years before the end of its last output (the
    whole run if shorter, with a warning), and the length of that window in years (360-day calendar)."""
    end, start = V['t_bounds'].values[-1, 1], V['t_bounds'].values[0, 0]
    window = min(years * DAYS_PER_YEAR * 86400, (end - start).total_seconds())
    if window < years * DAYS_PER_YEAR * 86400:
        print(f'WARNING: the run covers {window / 86400:g} days only, averaged over its full length')
    return int(sum((end - t).total_seconds() < window for t in V['t'].values)), window / (DAYS_PER_YEAR * 86400)


def mean_overturning(folder, experiment, years):
    """Stream function (z, y_f) [Sv] of the `experiment` run in `folder` averaged over its last `years` years, and the
    length of the average in years."""
    V = loading.open_outputs(folder, experiment, 'V_3D')
    last, length = last_outputs(V, years)
    return ocean.overturning(V.isel(t=slice(-last, None)), loading.grid_1_4deg()).compute(), length


def period_label(length):
    """Colour bar label of an average over `length` years."""
    if length == 1:
        return r'$\psi_z$ [Sv], mean of year 2'
    text = f'{length:g} year{"s" if length > 1 else ""}' if length >= 1 else f'{length * DAYS_PER_YEAR:g} days'
    return rf'$\psi_z$ [Sv], mean of the last {text}'


def compute(experiment, years):
    """Stream functions of the collected `experiment` runs of RUNS on the latitudes >= LAT_MIN: {'folders', 'psi':
    {run: (z, y)}, 'length': years averaged, 'lat', 'depth'}."""
    grid = loading.grid_1_4deg()
    lat = grid.domain.gphiv.mean('x_c').values
    kept = lat >= LAT_MIN
    folders = loading.collected_runs(RUNS, experiment, outputs=('V_3D',))
    psi, lengths = {}, []
    for name, folder in folders.items():
        p, length = mean_overturning(folder, experiment, years)
        psi[name] = p.isel(y_f=kept).values
        lengths.append(length)
        print(f'{name}: {folder}, mean of {length:g} years, psi in [{np.nanmin(psi[name]):.1f}, '
              f'{np.nanmax(psi[name]):.1f}] Sv')
    return {'folders': folders, 'psi': psi, 'length': min(lengths), 'lat': lat[kept], 'depth': grid.depth()}


def plot(computed):
    """The stream functions side by side on one colour scale."""
    psi, lat, depth = computed['psi'], computed['lat'], computed['depth']
    half_range = float(np.nanpercentile(np.abs(np.stack(list(psi.values()))), PSI_PERCENTILE))
    half_range = PSI_STEP * np.ceil(half_range / PSI_STEP)
    levels = np.arange(-half_range, half_range + PSI_STEP / 2, PSI_STEP)
    levels = levels[np.abs(levels) > PSI_STEP / 2]
    fig, axs = plt.subplots(1, len(psi), figsize=(2.75 * len(psi), 1.9), sharey=True, squeeze=False,
                            gridspec_kw={'wspace': 0.05})
    for j, (name, p) in enumerate(psi.items()):
        ax = axs[0, j]
        pm = ax.pcolormesh(lat, stretch(depth), p, cmap='cmo.balance', vmin=-half_range, vmax=half_range,
                           shading='nearest', rasterized=True)
        ax.contour(lat, stretch(depth), p, levels=levels, colors='k', linewidths=0.3)
        ax.set_title(f'{panel_letter(j)}) {NAMES[name]}', loc='left')
        depth_axis(ax, DEPTH_MAX, DEPTH_TICKS)
        ax.set_xlabel('latitude [°N]')
    axs[0, 0].set_ylabel('depth [m]')
    fig.colorbar(pm, ax=axs, fraction=0.03, pad=0.02, label=period_label(computed['length']))
    return fig


def main():
    """Compute, plot and save both rows."""
    for period, (experiment, years) in EXPERIMENTS.items():
        computed = compute(experiment, years)
        save(plot(computed), f'fig10_amoc_{period}.pdf', list(computed['folders'].values()))


if __name__ == '__main__':
    main()
