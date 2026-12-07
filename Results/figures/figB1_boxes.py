"""Figure B1 (fig:boxes): the Bottom Water (BW) and Deep Water (DW) boxes of the box metrics of Table B1, drawn from
the same definition (`ocean.box_masks`) on the 1° grid.

Meridional section (latitude, depth) of the box of each cell of the grid, the depth of a cell being its gdept_0:
DW = 500 m < depth < 1500 m and |latitude| < 30°; BW = depth >= 1500 m or |latitude| >= 30°; the cells above 500 m
within 30° of the equator belong to neither. A column of the basin interior is shown (index COLUMN along x); grey:
land.

Reads: the 1° reference grid only.
Writes: figB1_boxes.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import loading
import ocean
from plotting import depth_axis, save, stretch

COLUMN = 30
BOX_COLORS = {'neither': '#f0f0f0', 'DW': '#fdae61', 'BW': '#2c7bb6'}
DEPTH_MAX, DEPTH_TICKS = 4000, (0, 100, 250, 500, 1000, 1500, 2000, 3000, 4000)


def compute():
    """Box of every cell of the section x = COLUMN: {'lat': (y,), 'depth': (z,), 'box': (z, y) 0 neither, 1 DW, 2 BW,
    NaN land}."""
    grid = loading.grid_1deg()
    boxes = {b: m.isel(x_c=COLUMN).transpose('z_c', 'y_c').values for b, m in ocean.box_masks(grid).items()}
    box = np.where(boxes['DW'], 1., np.where(boxes['BW'], 2., 0.))
    return {'lat': grid.mask.gphit.isel(x_c=COLUMN).values, 'depth': grid.depth(),
            'box': np.where(grid.tmask()[:, :, COLUMN], box, np.nan)}


def plot(computed):
    """The box section, with the box limits drawn as lines."""
    fig, ax = plt.subplots(figsize=(4.5, 2.4))
    ax.set_facecolor('#999')
    ax.pcolormesh(computed['lat'], stretch(computed['depth']), computed['box'],
                  cmap=ListedColormap(list(BOX_COLORS.values())), vmin=-0.5, vmax=2.5, shading='nearest')
    for lat in (-ocean.BOX_LAT, ocean.BOX_LAT):
        ax.axvline(lat, color='k', linewidth=0.6, linestyle='--')
    for depth in (ocean.BOX_TOP, ocean.BOX_DEPTH):
        ax.axhline(stretch(depth), color='k', linewidth=0.6, linestyle='--')
    depth_axis(ax, DEPTH_MAX, DEPTH_TICKS)
    ax.set_xlabel('latitude [°N]')
    ax.set_ylabel('depth [m]')
    ax.legend(handles=[Patch(color=c, label=n) for n, c in BOX_COLORS.items()], loc='lower center', ncol=3,
              frameon=False, bbox_to_anchor=(0.5, 1.0))
    return fig


def main():
    """Compute, plot and save the figure."""
    save(plot(compute()), 'figB1_boxes.pdf', [loading.GRID_1DEG])


if __name__ == '__main__':
    main()
