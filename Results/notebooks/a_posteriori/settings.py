#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paths and constants shared by the a posteriori steps, and the helpers to find their `aposteriori/` folders.

Every step works under ``<INFERENCE>/<PREFIX>/<constraint>/<timestamp>/aposteriori/``. INFERENCE is built from
$OCEANDATA, so the same scripts run on any machine holding the generation tree (on Jean-Zay it is mirrored under
JZ_OCEANDATA). RUN / PREFIX follow the PAPER_RUN / PAPER_PREFIX environment variables (`Results/figures/loading.py`
reads PAPER_RUN too, but always reads the paper runs of the `optimal` folder).
The constants of the Jean-Zay section are only used by the Jean-Zay paths of steps 3 and 4 and by `sync_jz.py`.
"""
import json
import os
from datetime import datetime
from glob import glob

RUN = os.environ.get('PAPER_RUN', 'tav0h83b')
PREFIX = os.environ.get('PAPER_PREFIX', 'optimal')
MODEL_REL = f'models/dino-fusion/{RUN}'
INFERENCE = f'{os.environ["OCEANDATA"]}/{MODEL_REL}/inference'
# Reference runs of `Results/a_posteriori/convert_state.py` (BASE_REFERENCES), relative to $OCEANDATA.
REFERENCES_REL = 'Dino-Fusion-Data/Restart-format'

APOSTERIORI = 'aposteriori'
DATA_RUN = 'data'                          # folder of the training states of step 0, next to the constraint folders
DATA_STATES = 'states.npy'                 # its states, not named generated.npy so the generation loaders skip them
DATA_BATCH = 16                            # as the batch of a generation
SELECTION = 'selection.json'
LAUNCH = 'launch.json'
COLLECT = 'collect.json'
NEMO_RUN = 'nemo_run'
RESULTS = 'results'

# NEMO DINO 1/4° run template: the restart0/ folder of the `diffusion` branch of Dinonline (namelists, XIOS xml, job
# scripts, scripts/setup_links.sh that downloads the forcing climatology from a release of the repository).
NNEMO_REPO = 'https://github.com/Etienne-Meunier/Dinonline.git'
NNEMO_BRANCH = 'diffusion'
NEMO_DIR = 'restart0'                      # run directory inside the clone
RESTART_CONFIG = 'restart.config'          # single line `cn_ocerst_in=<restart>`, copied into namelist_cfg by the job
NAMELIST = 'namelist_cfg'
JOB_SCRIPT = 'jobs/launch.sh'
MPMD = 'jobs/mpmd.conf'                    # `<ranks> <executable>` lines run by srun --multi-prog
FILE_DEF = 'file_def_nemo-oce.xml'         # XIOS outputs, recorded in the launch record
RESTART_LINK = 'restart_1_4deg.nc'         # link to the 1/4° restart in NEMO_DIR, read with cn_ocerst_indir = '.'
REQUIRED_LINKS = ['emp_climatology_1_4deg.nc']  # links of setup_links.sh read by the run
STALE_LINKS = ['diffusion_states']         # committed link to a purged Jean-Zay folder, unused

# Restart protocol: its files in aposteriori/ and the namelist_cfg values its runs need. The 1/4° restart holds only the
# generated tn, sn, sshn, zero un, vn and the calendar of the 1/4° reference restart (kt = 10800000, date 0249/12/01),
# whose forcing phase (kt / 120) mod 360 days starts the runs on forcing day 0 (1 January).
# NEMO reads tb, ub, sshb and the *_b forcing fields unless ln_1st_euler. Without sshb, NEMO 4.2 forces it with a
# warning (domain.F90): set explicitly so the run does not rely on that fallback.
PROTOCOLS = {
    'minimal': dict(restart_1deg='restart_1deg_minimal.nc', restart_1_4deg='restart_1_4deg_minimal.nc',
                    conversion='conversion_minimal.json', namelist={'ln_1st_euler': '.true.'}),
}

# NEMO experiments of the paper. Each has its restart protocol, its own run directory, launch record and results folder
# in aposteriori/ (`experiment_paths`), its length (time steps of rn_Dt = 720 s, 120 per day), the XIOS output template
# of Dinonline restart0 copied onto FILE_DEF and the sbatch options (Jean-Zay only) added to those of jobs/launch.sh.
EXPERIMENTS = {
    # 2 months (60 days), daily means of the 3D fields, ~12 GB of outputs per run: Figures 7, 9, 10
    'daily_2m_minimal': dict(protocol='minimal', suffix='_daily_2m_minimal', nsteps=7200,
                             file_def='file_def_nemo-oce_daily.xml', sbatch=['--qos=qos_cpu-dev', '--time=01:00:00']),
    # 2 weeks (14 days): Figure 8
    'daily_2w_minimal': dict(protocol='minimal', suffix='_daily_2w_minimal', nsteps=1680,
                             file_def='file_def_nemo-oce_daily.xml', sbatch=['--qos=qos_cpu-dev', '--time=00:30:00']),
    # 2 years (720 days), 7-day means of the 3D fields and daily means of the 2D fields, ~25 GB per run: Figures 9,
    # 10, 11
    'weekly_2y_minimal': dict(protocol='minimal', suffix='_weekly_2y_minimal', nsteps=86400,
                              file_def='file_def_nemo-oce_weekly.xml', sbatch=['--qos=qos_cpu-dev', '--time=02:00:00']),
}
DEFAULT_EXPERIMENT = 'daily_2m_minimal'

EXP = 'DINO'                               # cn_exp of namelist_cfg, prefix of the NEMO files
REBUILD = 'rebuild_nemo.exe'               # in NEMO_DIR, reads its arguments from the namelist file `nam_rebuild` of the cwd
REBUILD_DONE = 'NEMO rebuild completed successfully'  # last line printed by a successful rebuild_nemo.exe
NEMO_END = 'AAAAAAAA'                      # last line of ocean.output of a NEMO run that ended normally
RESTART_DIMS = {'y': 797, 'x': 242, 'nav_lev': 36}

# ---------------------------------------------------------------------------------------------------------------------
# Jean-Zay only. Everything of the project lives under JZ_ROOT; JZ_OCEANDATA mirrors the local $OCEANDATA layout (set
# OCEANDATA to it on JZ). JZ_HOST (ssh alias used by rsync), JZ_ROOT and JZ_ACCOUNT (slurm project) are read from the
# environment; the defaults are placeholders.
# ---------------------------------------------------------------------------------------------------------------------
JZ_HOST = os.environ.get('JZ_HOST', 'jean-zay')
JZ_ROOT = os.path.join(os.environ.get('JZ_ROOT', '/path/to/jean-zay/project'), '')
JZ_ACCOUNT = os.environ.get('JZ_ACCOUNT', 'your_project')
JZ_OCEANDATA = f'{JZ_ROOT}oceandata/'
# `nnemo.sh <dest> <branch>` (https://github.com/Etienne-Meunier/nnemo) runs `rm -rf <dest>`, shallow-clones the branch
# of NNEMO_REPO into <dest> and runs <dest>/restart0/scripts/setup_links.sh.
NNEMO = f'{JZ_ROOT}nnemo.sh'
# Bare clone of NNEMO_REPO on JZ, cloned from instead of GitHub when it exists (GitHub is not always reachable from the
# login nodes).
NNEMO_MIRROR = f'{JZ_ROOT}code/Dinonline.git'
# Environment of jobs/launch.sh, needed by rebuild_nemo.exe and ncdump.
MODULES = ('module purge; module load intel-compilers/19.0.4 intel-mpi/19.0.4 hdf5/1.10.5-mpi netcdf/4.7.2-mpi '
           'netcdf-fortran/4.5.2-mpi')
REBUILD_THREADS = 4                        # OpenMP threads of rebuild_nemo.exe
REBUILD_SBATCH = [f'--account={JZ_ACCOUNT}@cpu', '--qos=qos_cpu-dev', '--ntasks=1',
                  f'--cpus-per-task={REBUILD_THREADS}', '--hint=nomultithread', '--time=00:30:00']


def timestamp(path):
    """Date of a generation folder `.../<ddmmyy-HHMMSS>`, as named by `Diffusion_Model/generate.py`."""
    return datetime.strptime(os.path.basename(os.path.normpath(path)), '%d%m%y-%H%M%S')


def aposteriori_dirs(inference=INFERENCE, prefix=PREFIX, required=SELECTION, constraints=None):
    """``<inference>/<prefix>/<constraint>/<timestamp>/aposteriori/`` folders holding the file `required`, keyed by constraint.

    `constraints` restricts the result to these names. A constraint with several timestamps keeps the latest.
    """
    found = {}
    for path in glob(f'{inference}/{prefix}/*/*/{APOSTERIORI}/{required}'):
        generation = os.path.dirname(os.path.dirname(path))
        constraint = os.path.basename(os.path.dirname(generation))
        if constraints is None or constraint in constraints:
            found.setdefault(constraint, []).append(generation)
    return {c: f'{max(g, key=timestamp)}/{APOSTERIORI}' for c, g in sorted(found.items())}


def experiment_paths(experiment):
    """Names, inside aposteriori/, of the run directory, launch record and results folder of `experiment` (EXPERIMENTS key),
    and of the 1/4° restart and conversion record of its restart protocol."""
    setup = EXPERIMENTS[experiment]
    protocol = PROTOCOLS[setup['protocol']]
    return dict(nemo_run=f'{NEMO_RUN}{setup["suffix"]}', launch=f'{os.path.splitext(LAUNCH)[0]}{setup["suffix"]}.json',
                results=f'{RESULTS}{setup["suffix"]}', restart_1_4deg=protocol['restart_1_4deg'],
                conversion=protocol['conversion'])


def read_json(path):
    """Content of the json file `path`."""
    with open(path) as f:
        return json.load(f)


def write_json(path, content):
    """Write `content` in the json file `path`, indented."""
    with open(path, 'w') as f:
        json.dump(content, f, indent=2, default=str)
    print(f'Saved {path}')
