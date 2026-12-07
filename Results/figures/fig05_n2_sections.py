"""Figure 5 (fig:n2_sections): zonal section of the squared buoyancy frequency N^2, averaged over the states of each
setting. Two PDFs: top, the training states and the states generated without constraint; bottom, the increasing
density constraint (eta = 30) and the T,S mean constraint.

N^2 is the TEOS-10 `gsw.Nsquared` at the interface between consecutive levels (`ocean.brunt_vaisala`), placed at the
mid-depth of the two T levels; its zonal mean is weighted by the volume of the lower cell over the wet interfaces
(`ocean.n2_sections`). The colour coordinate is asinh(N^2 / N2_LINTHRESH), linear below N2_LINTHRESH and logarithmic
above, red where N^2 < 0 (density inversions); inset: its profile averaged between 65°S and 45°S. The fraction of the
section cells above DEPTH_MAX with N^2 < 0 is printed.

Reads: optimal/{data, none, <PAPER_DENSITY_RUN>, zero_mean_border0}.
Writes: fig05_n2_sections_a.pdf, fig05_n2_sections_b.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

import loading
import ocean
from plotting import NAMES, depth_axis, panel_letter, profile_inset, save, stretch

ROWS = {'a': [loading.DATA, loading.NONE], 'b': [loading.DENSITY, loading.TS_MEAN]}
N2_LINTHRESH = 1e-7                       # [s-2]
N2_LEVELS = np.arange(-10., 10.1, 1.)     # asinh(N^2 / N2_LINTHRESH)
N2_TICKS = (-1e-4, -1e-5, -1e-6, -1e-7, 0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)  # [s-2]
DEPTH_MAX = 3500                          # [m]
TICKS = (0, 100, 250, 500, 1000, 1500, 2000, 3000)


def compute():
    """Mean zonal N^2 section of every source: {'depth': interface depths (z - 1,), 'lat', 'n2': {source: (z - 1,
    y)}, 'unstable': {source: fraction of the wet section cells above DEPTH_MAX with N^2 < 0}}."""
    grid = loading.grid_1deg()
    depth = grid.depth()
    depth_n2 = 0.5 * (depth[:-1] + depth[1:])
    n2, unstable = {}, {}
    for s in [s for row in ROWS.values() for s in row]:
        n2[s] = np.nanmean(ocean.n2_sections(loading.to_dataset(loading.load_run(s)), grid), axis=0)
        shown = n2[s][depth_n2 <= DEPTH_MAX]
        wet = np.isfinite(shown)
        unstable[s] = float((shown[wet] < 0).mean())
        print(f'{s}: N^2 < 0 on {unstable[s]:.4f} of the {wet.sum()} wet section cells above {DEPTH_MAX} m')
    return {'depth': depth_n2, 'lat': grid.latitude(), 'n2': n2, 'unstable': unstable}


def n2_label(v):
    """Tick label of an N^2 value [s-2]: 0 or a signed power of ten."""
    return '0' if v == 0 else f'{"−" if v < 0 else ""}1e{round(np.log10(abs(v)))}'


def plot_n2_section(ax, section, lat, depth, title):
    """Contour asinh(N^2 / N2_LINTHRESH) of a (depth, lat) N^2 section on the stretched depth axis, with its channel
    profile as inset. Returns the filled contours."""
    y = stretch(depth)
    a = np.arcsinh(section / N2_LINTHRESH)
    cf = ax.contourf(lat, y, a, levels=N2_LEVELS, cmap='cmo.balance_r', extend='both')
    ax.contour(lat, y, a, levels=N2_LEVELS, colors='k', linewidths=0.3)
    for b in ocean.CHANNEL:
        ax.axvline(x=b, color='gray', linestyle='dashed', linewidth=1)
    ax.set_title(title, loc='left')
    depth_axis(ax, DEPTH_MAX, TICKS)
    profile = np.arcsinh(ocean.channel_profile(section, lat) / N2_LINTHRESH)
    profile_inset(ax, profile, y, (N2_LEVELS[0], N2_LEVELS[-1]), DEPTH_MAX, TICKS)
    return cf


def plot(computed):
    """One figure per row of ROWS: {row name: figure}."""
    figs = {}
    for name, row in ROWS.items():
        fig, axs = plt.subplots(1, len(row), figsize=(3.4 * len(row), 1.9), sharey=True, squeeze=False,
                                gridspec_kw={'wspace': 0.05})
        for j, s in enumerate(row):
            cf = plot_n2_section(axs[0, j], computed['n2'][s], computed['lat'], computed['depth'],
                                 f'{panel_letter(j)}) {NAMES[s]}')
            axs[0, j].set_xlabel('latitude [°N]')
        axs[0, 0].set_ylabel('depth [m]')
        bar = fig.colorbar(cf, ax=axs, label='$N^2$ [s$^{-2}$]', fraction=0.03, pad=0.02)
        bar.set_ticks(np.arcsinh(np.array(N2_TICKS) / N2_LINTHRESH), labels=[n2_label(v) for v in N2_TICKS])
        figs[name] = fig
    return figs


def main():
    """Compute, plot and save both rows."""
    for name, fig in plot(compute()).items():
        sources = [loading.data_dir() if s == loading.DATA else loading.run_dir(s) for s in ROWS[name]]
        save(fig, f'fig05_n2_sections_{name}.pdf', sources)


if __name__ == '__main__':
    main()
