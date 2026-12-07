"""Shared plotting helpers of the paper figures: style, run labels, the stretched depth axis, the zonal section panel
with its channel profile inset, the map panels, and `save`, which writes a figure with its provenance."""
import inspect
import os
import subprocess

import cmocean  # noqa: F401  (registers the cmo.* colour maps used by name)
import matplotlib.pyplot as plt
import numpy as np

import loading
from ocean import CHANNEL, channel_profile

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7})

NAMES = {loading.DATA: 'Data',
         loading.NONE: 'No constraint',
         loading.BORDER: 'Boundary projection',
         loading.TS_MEAN: 'T,S mean constraint',
         'mean_density_border0': 'Mean density constraint',
         'negative_grad_density_huber_insitu_border0_30': r'Increasing $\rho$ constraint, $\eta = 30$',
         'negative_grad_density_huber_border0_30': r'Increasing $\rho_0$ constraint, $\eta = 30$'}
NAMES.setdefault(loading.DENSITY, loading.DENSITY)
DENSITY_SHORT = r'Increasing $\rho$' if '_insitu' in loading.DENSITY else r'Increasing $\rho_0$'
COLORS = {loading.DATA: 'k', loading.NONE: 'C0', loading.DENSITY: 'C1', loading.TS_MEAN: 'C2'}
SIGMA_LEVELS = np.arange(22., 28.51, 0.5)    # [kg m-3]
SIGMA_LABEL = r'$\sigma_0$ [kg m$^{-3}$ - 1000]'
PROFILE_RANGE = (25., 28.5)                  # [kg m-3], x range of the channel profile insets
DEPTH_POWER = 0.625
DEPTH_TICKS = (0, 100, 250, 500, 1000, 1500, 2000, 3000)


def panel_letter(k):
    """Letter of the k-th panel (0-based): a ... z, then aa, ab, ..."""
    return chr(ord('a') + k) if k < 26 else panel_letter(k // 26 - 1) + chr(ord('a') + k % 26)


def stretch(depth):
    """Stretched depth coordinate depth ** DEPTH_POWER of the section panels, which widens the upper ocean."""
    return np.asarray(depth) ** DEPTH_POWER


def depth_axis(ax, depth_max, ticks, labels=True):
    """Inverted stretched depth axis down to `depth_max` [m], ticks at `ticks` [m], labelled when `labels`."""
    ax.set_ylim(stretch(depth_max), 0)
    ax.set_yticks(stretch(ticks))
    ax.set_yticklabels([str(d) for d in ticks] if labels else [])


def profile_inset(ax, profile, y, xlim, depth_max=3500, ticks=DEPTH_TICKS, width=2.):
    """Draw `profile` against the stretched depth `y` as a black line in a grey inset on the right of `ax`, over
    `xlim`, with the depth axis of `ax` and no tick labels. Returns the inset."""
    # Axes.inset_axes, not the axes_grid1 one: its locator misplaces rasterized meshes with bbox_inches='tight'.
    inset = ax.inset_axes([0.85, 0, 0.15, 1])
    inset.plot(profile, y, color='black', linewidth=width)
    inset.set_facecolor('gray')
    inset.patch.set_alpha(0.4)
    inset.set_xlim(xlim)
    depth_axis(inset, depth_max, ticks, labels=False)
    inset.set_xticklabels([])
    inset.grid(True, linestyle='--', alpha=0.5)
    return inset


def plot_section(ax, section, lat, depth, title, profile=None, depth_max=3500, ticks=DEPTH_TICKS, lines=0.6,
                 profile_width=2.):
    """Contour a (depth, lat) sigma_0 section on SIGMA_LEVELS over the stretched depth axis, the CHANNEL latitudes
    dashed, with `profile` (default: `channel_profile` of the section) as an inset. Returns the filled contours."""
    y = stretch(depth)
    cf = ax.contourf(lat, y, section, levels=SIGMA_LEVELS, cmap='cmo.deep_r', extend='both')
    ax.contour(lat, y, section, levels=SIGMA_LEVELS, colors='k', linewidths=lines)
    for b in CHANNEL:
        ax.axvline(x=b, color='gray', linestyle='dashed', linewidth=1)
    ax.set_title(title, loc='left')
    depth_axis(ax, depth_max, ticks)
    profile_inset(ax, channel_profile(section, lat) if profile is None else profile, y, PROFILE_RANGE, depth_max,
                  ticks, profile_width)
    return cf


def section_row(sections, titles, lat, depth, **kwargs):
    """Figure of the sigma_0 `sections` (list of (depth, lat)) side by side (`plot_section`, titles `titles` prefixed
    by the panel letter), with one colour bar; `kwargs` go to `plot_section`."""
    fig, axs = plt.subplots(1, len(sections), figsize=(3.4 * len(sections), 1.9), sharey=True, squeeze=False,
                            gridspec_kw={'wspace': 0.05})
    for j, (section, title) in enumerate(zip(sections, titles)):
        cf = plot_section(axs[0, j], section, lat, depth, f'{panel_letter(j)}) {title}', **kwargs)
        axs[0, j].set_xlabel('latitude [°N]')
    axs[0, 0].set_ylabel('depth [m]')
    fig.colorbar(cf, ax=axs, label=SIGMA_LABEL, fraction=0.03, pad=0.02).ax.invert_yaxis()
    return fig


def map_projection():
    """Orthographic projection of the basin maps (centred on 30°W, the DINO longitudes shifted by -60°)."""
    import cartopy.crs as ccrs
    return ccrs.Orthographic(central_longitude=-30, central_latitude=0)


def setup_map(ax, left_labels):
    """Coastlines, extent and gridlines of a basin map (longitudes shifted by -60°), latitude labels on the left if
    `left_labels`."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax.coastlines(alpha=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-60, 0, -70, 70], crs=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(), linewidth=0.5, color='black', alpha=0.7, linestyle='--')
    gl.top_labels = gl.right_labels = gl.bottom_labels = False
    gl.left_labels = left_labels
    gl.ylabel_style = {'size': 6}


def _provenance(sources, depth):
    """PDF metadata of the script `depth` frames up: Subject its docstring, Creator its path and the git commit of the
    package (``-dirty`` if the script is modified), Keywords the model and the input folders `sources`."""
    frame = inspect.stack()[depth].frame
    script = os.path.abspath(frame.f_globals.get('__file__', '<interactive>'))
    git = lambda *a: subprocess.run(['git', '-C', str(loading.PRP), *a], capture_output=True, text=True).stdout.strip()
    commit = git('rev-parse', '--short', 'HEAD') + ('-dirty' if git('status', '--porcelain', '--', script) else '')
    return {'Subject': (frame.f_globals.get('__doc__') or '').strip(), 'Creator': f'{script} @ {commit}',
            'Keywords': '\n'.join([f'model {loading.RUN}', *map(str, sources)])}


def save(fig, name, sources=(), **kwargs):
    """Save `fig` as `<PAPER_FIGURES>/<name>` (bbox_inches='tight' by default) with the provenance of the calling
    script as PDF metadata, and close it."""
    path = f'{loading.FIGURES}/{name}'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, metadata={'Title': os.path.basename(path)} | _provenance(sources, 2),
                **({'bbox_inches': 'tight'} | kwargs))
    plt.close(fig)
    print(f'Saved {path}')


def save_tex(text, name, sources=()):
    """Write the LaTeX `text` to `<PAPER_FIGURES>/<name>`, preceded by the provenance of the calling script as %
    comments."""
    path = f'{loading.FIGURES}/{name}'
    header = '\n'.join(f'{k}: {v}' for k, v in _provenance(sources, 2).items())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(''.join(f'% {line}\n' for line in header.splitlines()) + text)
    print(f'Saved {path}')
