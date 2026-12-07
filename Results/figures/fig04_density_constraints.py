"""Figure 4 (fig:density_profile_constraints): zonal sigma_0 section of the states generated with the increasing
density constraint (eta = 30) and with the T,S mean constraint, both with the boundary projection, averaged over the
16 states of each setting (`ocean.zonal_sections`), with the profile averaged between 65°S and 45°S as inset. Same
panels as the right part of Figure 2.

Reads: optimal/<PAPER_DENSITY_RUN>, optimal/zero_mean_border0.
Writes: fig04_density_constraints.pdf.
"""
import numpy as np

import loading
import ocean
from plotting import NAMES, save, section_row

SOURCES = [loading.DENSITY, loading.TS_MEAN]


def compute():
    """Mean zonal sigma_0 section (z - 1, y) of each source: {'depth', 'lat', 'sections': {source: (z - 1, y)}}."""
    grid = loading.grid_1deg()
    return {'depth': grid.depth()[:-1], 'lat': grid.latitude(),
            'sections': {s: np.nanmean(ocean.zonal_sections(loading.to_dataset(loading.load_run(s)), grid), axis=0)
                         for s in SOURCES}}


def main():
    """Compute, plot and save the figure."""
    computed = compute()
    save(section_row([computed['sections'][s] for s in SOURCES], [NAMES[s] for s in SOURCES], computed['lat'],
                     computed['depth']), 'fig04_density_constraints.pdf', [loading.run_dir(s) for s in SOURCES])


if __name__ == '__main__':
    main()
