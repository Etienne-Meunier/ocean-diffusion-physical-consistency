"""Figure 2 (fig:density_profile_unconstrained): stratification of the training states and of the states generated
without constraint. Two PDFs, placed side by side in the paper.

Left (`correlation`): Pearson correlation, over the states of each setting, between the basin mean sigma_0 of every
pair of levels (`ocean.basin_mean_sigma0`: area-weighted mean over the ocean cells of the level, deepest level
dropped), for the 16 training states and the 16 unconstrained states.

Right (`sections`): zonal sigma_0 section (`ocean.zonal_sections`), averaged over the states of each setting, with
the profile averaged between 65°S and 45°S as inset.

Reads: optimal/data, optimal/none.
Writes: fig02_density_unconstrained_correlation.pdf, fig02_density_unconstrained_sections.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

import loading
import ocean
from plotting import NAMES, save, section_row

SOURCES = [loading.DATA, loading.NONE]
TICK_DEPTHS = [5., 50., 100., 200., 500., 1000., 2000., 3300.]  # [m], the nearest levels get a tick


def tick_levels(depth):
    """Indices of the levels nearest to TICK_DEPTHS in `depth` (z,), sorted and distinct."""
    return sorted({int(np.abs(depth - d).argmin()) for d in TICK_DEPTHS})


def draw_matrix(ax, C, depth, levels, ylabels=True, vmax=1.):
    """Draw the level x level matrix `C` on `ax` (RdBu_r in [-vmax, vmax], one cell per level), ticks at `levels`
    labelled by their depth [m] (every other one on x). Returns the image."""
    im = ax.imshow(C, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest', aspect='auto')
    ax.set_xticks(levels[::2])
    ax.set_xticklabels([f'{depth[k]:.0f}' for k in levels[::2]])
    ax.set_yticks(levels)
    ax.set_xlabel('depth [m]')
    if ylabels:
        ax.set_yticklabels([f'{depth[k]:.0f}' for k in levels])
        ax.set_ylabel('depth [m]', labelpad=1)
    else:
        ax.set_yticklabels([])
    return im


def compute():
    """Level correlation matrices and mean sections of SOURCES: {'depth', 'lat', 'C': {source: (z - 1, z - 1)},
    'sections': {source: (z - 1, y)}}."""
    grid = loading.grid_1deg()
    datasets = {s: loading.to_dataset(loading.load_run(s)) for s in SOURCES}
    return {'depth': grid.depth()[:-1], 'lat': grid.latitude(),
            'C': {s: np.corrcoef(ocean.basin_mean_sigma0(ds, grid).T) for s, ds in datasets.items()},
            'sections': {s: np.nanmean(ocean.zonal_sections(ds, grid), axis=0) for s, ds in datasets.items()}}


def plot_correlation(computed):
    """One correlation panel per source and a shared colour bar."""
    depth, C = computed['depth'], computed['C']
    levels = tick_levels(depth)
    fig, axs = plt.subplots(1, len(SOURCES), figsize=(1.7 * len(SOURCES) + 0.4, 1.9), squeeze=False,
                            gridspec_kw={'wspace': 0.08})
    for k, (ax, source) in enumerate(zip(axs[0], SOURCES)):
        im = draw_matrix(ax, C[source], depth, levels, ylabels=k == 0)
        ax.set_title(NAMES[source], loc='left')
    fig.colorbar(im, ax=axs[0], label=r'correlation $r$ of basin-mean $\sigma_0$', fraction=0.05, pad=0.03,
                 ticks=np.linspace(-1, 1, 5))
    return fig


def main():
    """Compute, plot and save both panels."""
    computed = compute()
    sources = [loading.data_dir(), loading.run_dir(loading.NONE)]
    save(plot_correlation(computed), 'fig02_density_unconstrained_correlation.pdf', sources)
    save(section_row([computed['sections'][s] for s in SOURCES], [NAMES[s] for s in SOURCES], computed['lat'],
                     computed['depth']), 'fig02_density_unconstrained_sections.pdf', sources)


if __name__ == '__main__':
    main()
