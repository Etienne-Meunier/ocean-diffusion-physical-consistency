"""Where the paper analysis finds its inputs, and how it opens them.

Every figure script reads three kinds of inputs, all under the data root `$OCEANDATA`:

- the reference NEMO grids of DINO (`Dino-Fusion-Data/Restart-format/`): the 1° grid of the generated states
  (`1deg_restart`) and the 1/4° grid of the a posteriori runs (`restart25_arch`), opened with xnemogcm (`Grid`);
- the sampling runs written by `Diffusion_Model/generate.py` under `<INFERENCE>` =
  `$OCEANDATA/models/dino-fusion/<PAPER_RUN>/inference`, one folder `<prefix>/<run>/<ddmmyy-HHMMSS>/` per run holding
  the normalised states `generated.npy` (member, channel, y, x) and their `args.json`; and the 16 training states the a
  posteriori data run starts from (`optimal/data/<timestamp>/states.npy`, same layout);
- the a posteriori NEMO runs of `Results/notebooks/a_posteriori/`, in `<run folder>/aposteriori/`: the selected member
  and its 1/4° restart, and the XIOS outputs of each experiment in `results_<experiment>/`.

The normalised states are turned into physical fields (conservative temperature `toce` [°C] and absolute salinity
`soce` [g kg-1] on the 36 levels, sea surface height `ssh` [m]) by the inverse normalisation of the training pipeline
(`to_dataset`, `pipelines.State.Observer`), the same code the sampler uses.

Environment variables: OCEANDATA (required), PAPER_RUN (model folder, default tav0h83b), PAPER_DENSITY_RUN (the
increasing density run shown in the figures, default negative_grad_density_huber_insitu_border0_30), PAPER_SWEEP
(folder of the eta sweep, default sweep_negative_grad_density_huber_insitu_border0) and PAPER_FIGURES (output folder of the figures,
default `Results/figures/output` of this package).
"""
import os
import sys
import warnings
from datetime import datetime
from functools import lru_cache
from glob import glob
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import xgcm
import xnemogcm as xn

PRP = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PRP / 'Diffusion_Model'), str(PRP), str(PRP / 'Results' / 'analysis_scripts'),
                str(PRP / 'Results' / 'notebooks' / 'a_posteriori')]

from configs.base_config import TrainingConfig  # noqa: E402
from pipelines.State import Observer  # noqa: E402
from settings import (COLLECT, DATA_RUN, DATA_STATES, EXP, REFERENCES_REL, SELECTION, aposteriori_dirs,  # noqa: E402
                      experiment_paths, read_json)

warnings.filterwarnings('ignore', 'Mean of empty slice', RuntimeWarning)
warnings.filterwarnings('ignore', 'invalid value encountered', RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

OCEANDATA = os.environ['OCEANDATA']
RUN = os.environ.get('PAPER_RUN', 'tav0h83b')
INFERENCE = f'{OCEANDATA}/models/dino-fusion/{RUN}/inference'
REFERENCES = f'{OCEANDATA}/{REFERENCES_REL}'
GRID_1DEG, GRID_1_4DEG = f'{REFERENCES}/1deg_restart', f'{REFERENCES}/restart25_arch'
FIGURES = os.environ.get('PAPER_FIGURES', str(PRP / 'Results' / 'figures' / 'output'))

PREFIX = 'optimal'
DATA = DATA_RUN
NONE = 'none'
BORDER = 'none_border0'
TS_MEAN = 'zero_mean_border0'
DENSITY = os.environ.get('PAPER_DENSITY_RUN', 'negative_grad_density_huber_insitu_border0_30')
SWEEP = os.environ.get('PAPER_SWEEP', 'sweep_negative_grad_density_huber_insitu_border0')

EXPERIMENT_2M = 'daily_2m_minimal'
EXPERIMENT_2W = 'daily_2w_minimal'
EXPERIMENT_2Y = 'weekly_2y_minimal'


def timestamp(path):
    """Date of a run folder `.../<ddmmyy-HHMMSS>[/file]`, as named by `Diffusion_Model/generate.py`."""
    path = Path(path)
    name = path.name if path.suffix == '' else path.parent.name
    return datetime.strptime(name, '%d%m%y-%H%M%S')


def latest(pattern):
    """Folder of the latest-timestamp match of the glob `pattern` of a file inside a `<timestamp>/` folder, None if no
    match."""
    matches = glob(pattern)
    return os.path.dirname(max(matches, key=timestamp)) if matches else None


def run_dir(name, prefix=PREFIX):
    """Folder `<INFERENCE>/<prefix>/<name>/<timestamp>` of the latest generation of a sampling run."""
    folder = latest(f'{INFERENCE}/{prefix}/{name}/*/generated.npy')
    if folder is None:
        sys.exit(f'No generation for {prefix}/{name} in {INFERENCE}')
    return folder


def load_states(folder, file='generated.npy'):
    """Normalised states (member, channel, y, x) of `folder/file` as a float32 torch tensor."""
    return torch.from_numpy(np.load(f'{folder}/{file}'))


@lru_cache
def load_run(name, prefix=PREFIX):
    """Normalised states of the latest generation of the run `prefix/name`, or of the 16 training states of the data
    run for `name` == DATA."""
    if name == DATA:
        return load_states(data_dir(), DATA_STATES)
    return load_states(run_dir(name, prefix))


def run_args(name, prefix=PREFIX):
    """args.json of the latest generation of the run `prefix/name` (loss, eta, batch, seed, projection, ...)."""
    return read_json(f'{run_dir(name, prefix)}/args.json')


def data_dir():
    """Folder of the 16 training states of the a posteriori data run, `<INFERENCE>/optimal/data/<timestamp>`."""
    folder = latest(f'{INFERENCE}/{PREFIX}/{DATA_RUN}/*/{DATA_STATES}')
    if folder is None:
        sys.exit(f'No data batch {PREFIX}/{DATA_RUN}/*/{DATA_STATES} in {INFERENCE}')
    return folder


def sweep_dirs(sweep=SWEEP):
    """Generation folder of every run of the eta sweep `sweep`, `<INFERENCE>/<sweep>/<constraint>_<eta>/<timestamp>`,
    keyed by its eta (read from args.json), sorted by eta."""
    dirs = {}
    for path in sorted(glob(f'{INFERENCE}/{sweep}/*/*/generated.npy'), key=timestamp):
        folder = os.path.dirname(path)
        dirs[float(read_json(f'{folder}/args.json')['eta'])] = folder
    if not dirs:
        sys.exit(f'No generation in {INFERENCE}/{sweep}')
    return dict(sorted(dirs.items()))


@lru_cache
def observer():
    """`pipelines.State.Observer` of the training configuration: the inverse normalisation of the model states."""
    return Observer('data', TrainingConfig(), device='cpu')


def to_dataset(x, grid=None):
    """Physical fields of the normalised states x (member, channel, y, x): Dataset of toce, soce (member, z_c, y_c,
    x_c) [°C, g kg-1] and ssh (member, y_c, x_c) [m], with the coordinates of the T points of the 1° grid. Land
    values are whatever the model generated: mask them with the tmask of the grid."""
    grid = grid or grid_1deg()
    with torch.no_grad():
        fields = {k: v.cpu().numpy() for k, v in observer().unnormalized(x).items()}
    dims = {3: ('member', 'y_c', 'x_c'), 4: ('member', 'z_c', 'y_c', 'x_c')}
    return xr.Dataset({k: (dims[v.ndim], v) for k, v in fields.items()},
                      coords={c: grid.mask[c] for c in ('z_c', 'y_c', 'x_c', 'gphit', 'glamt', 'gdept_0')})


def _open_grid_file(path):
    """A NEMO domain_cfg or mesh_mask file opened with `xnemogcm.open_domain_cfg`, its float64 and int8 variables and
    float64 coordinates cast to float32."""
    ds = xn.open_domain_cfg(files=[path]).chunk('auto')
    for name in ds.data_vars:
        if ds[name].dtype in (np.float64, np.int8):
            ds[name] = ds[name].astype('float32')
    return ds.assign_coords({c: ds[c].astype('float32') for c in ds.coords if ds[c].dtype == np.float64})


class Grid:
    """A DINO NEMO grid: `domain` (domain_cfg_out.nc) and `mask` (mesh_mask.nc) on the xnemogcm dimensions (z_c, y_c,
    x_c for T points, *_f for the faces), and `xgrid`, the xgcm grid of the domain with the NEMO metrics (e1*, e2*, e3*).

    The float32 cast of `_open_grid_file` is the precision every number of the paper was computed with.
    """

    def __init__(self, folder):
        self.folder = folder
        self.domain = _open_grid_file(f'{folder}/domain_cfg_out.nc')
        self.mask = _open_grid_file(f'{folder}/mesh_mask.nc')
        self.xgrid = xgcm.Grid(self.domain, metrics=xn.get_metrics(self.domain), periodic=False)

    def tmask(self):
        """Ocean T cells, bool numpy (z, y, x)."""
        return self.mask.tmask.values.astype(bool)

    def latitude(self):
        """Latitude [°N] of each T row (y,), mean of gphit along x."""
        return self.mask.gphit.mean('x_c').values

    def depth(self):
        """Nominal depth [m] of the T levels (z,), gdept_1d."""
        return self.mask.gdept_1d.values


@lru_cache
def grid_1deg():
    """`Grid` of the 1° reference run, the grid of the generated and training states."""
    return Grid(GRID_1DEG)


@lru_cache
def grid_1_4deg():
    """`Grid` of the 1/4° reference run, the grid of the a posteriori runs (they do not write their own)."""
    return Grid(GRID_1_4DEG)


def collected_runs(names, experiment, prefix=PREFIX, outputs=()):
    """`aposteriori/` folder of each run of `names` (every run of `prefix` when None) whose NEMO run of `experiment` is
    collected (`results_<experiment>/collect.json`) and holds the XIOS outputs `outputs` (e.g. 'T_3D'), keyed by run
    name in the order of `names`. The others are reported and skipped; the script exits if none is left."""
    folders = aposteriori_dirs(prefix=prefix, constraints=names)
    runs = {}
    for name in folders if names is None else names:
        folder = folders.get(name)
        results = folder and f'{folder}/{experiment_paths(experiment)["results"]}'
        if folder is None or not os.path.exists(f'{results}/{COLLECT}'):
            print(f'WARNING : no collected {experiment} run for {prefix}/{name}, skipped')
        elif missing := [o for o in outputs if not glob(f'{results}/{EXP}_*_grid_{o}.nc')]:
            print(f'WARNING : the {experiment} run of {prefix}/{name} has no {missing} outputs, skipped')
        else:
            runs[name] = folder
    if not runs:
        sys.exit(f'No collected {experiment} run with outputs {list(outputs)}. The NEMO outputs are not part of the data '
                 f'archive: regenerate them with steps 2 to 4 of Results/notebooks/a_posteriori (README.md, '
                 f'"Regenerating the a posteriori runs", and NEMO.md)')
    return runs


def open_outputs(folder, experiment, name):
    """XIOS output `name` ('T_3D', 'V_3D', ...) of the `experiment` run in the aposteriori folder `folder`, opened with
    `xnemogcm.open_nemo` on the 1/4° domain: dims t, z_c, y_c / y_f, x_c / x_f, with `t_bounds`. The glob starts with
    the NEMO experiment name so that macOS `._*` files are not matched."""
    results = f'{folder}/{experiment_paths(experiment)["results"]}'
    return xn.open_nemo(domcfg=grid_1_4deg().domain, files=sorted(glob(f'{results}/{EXP}_*_grid_{name}.nc')))


def open_initial_state(folder, experiment):
    """toce, soce (z_c, y_c, x_c) of the 1/4° restart the `experiment` run in `folder` starts from (its now fields tn,
    sn), on the 1/4° grid."""
    path = f'{folder}/{experiment_paths(experiment)["restart_1_4deg"]}'
    domain = grid_1_4deg().domain
    r = xr.open_dataset(path).isel(time_counter=0)[['tn', 'sn']]
    r = r.drop_vars(list(r.coords)).rename(nav_lev='z_c', y='y_c', x='x_c')
    return xr.Dataset({'toce': r.tn, 'soce': r.sn}).assign_coords({c: domain[c] for c in ('z_c', 'y_c', 'x_c')})


def selected_member(folder):
    """Normalised state (1, channel, y, x) of the member selected for the a posteriori run in `folder`
    (`selection.json`: its generation and member index)."""
    selection = read_json(f'{folder}/{SELECTION}')
    generated = np.load(f'{OCEANDATA}/{selection["generation_rel"]}/generated.npy', mmap_mode='r')
    return torch.from_numpy(np.array(generated[selection['member']:selection['member'] + 1]))


def selection(folder):
    """Content of the `selection.json` of the aposteriori folder `folder`."""
    return read_json(f'{folder}/{SELECTION}')

