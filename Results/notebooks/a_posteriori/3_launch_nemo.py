#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 : create the NEMO DINO 1/4° run of an experiment of EXPERIMENTS (--experiment, default DEFAULT_EXPERIMENT) for
every converted generation, and on Jean-Zay submit it.

For every <generation folder>/aposteriori/ holding the conversion record of the experiment's restart protocol (step 2,
conversion_minimal.json) :
    1. the run template restart0/ of the Dinonline `diffusion` branch is set up in aposteriori/<nemo_run>/ :
         Jean-Zay (default) : `nnemo.sh aposteriori/<nemo_run> diffusion` clones it (from NNEMO_MIRROR if it exists) and
             runs scripts/setup_links.sh (forcing climatology link)
         --prepare-only : `git clone --depth 1 --branch <--branch> <--repo>` (a URL or a local clone), or a copy of the
             restart0/ folder given with --template; the forcing climatology is linked from --climatology if given
       the run directory is <nemo_run>/restart0 ; the XIOS template of the experiment is copied onto FILE_DEF
    2. RESTART_LINK -> the 1/4° restart of the protocol in restart0 (a copy with --copy-restart), STALE_LINKS removed
    3. restart.config gets `cn_ocerst_in=RESTART_LINK`, namelist_cfg cn_ocerst_in = RESTART_LINK, nn_it000 =
       time_counter + 1, nn_itend = nn_it000 + nsteps - 1 (nsteps of the experiment, one restart at nn_itend) and the
       namelist values of the protocol (minimal: ln_1st_euler = .true., added to &namrun if absent)
    4. Jean-Zay : checks that the restart, the REQUIRED_LINKS targets and the executables of jobs/mpmd.conf exist, then
       sbatch jobs/launch.sh from restart0 with a per-constraint job name and log and the sbatch options of the
       experiment. --prepare-only : lists the missing inputs (restart, forcing link, ./nemo) and submits nothing; the run
       is then started by hand (see NEMO.md).
       Both write the launch record aposteriori/<launch> (job id or none, protocol, namelist, XIOS output groups), read
       by step 4.
<nemo_run> and <launch> are named by `experiment_paths` (nemo_run_daily_2m_minimal and launch_daily_2m_minimal.json for
daily_2m_minimal).

Dry run by default (prints the actions), --execute (or --submit) to execute them.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from xml.etree import ElementTree
from settings import (DEFAULT_EXPERIMENT, EXPERIMENTS, FILE_DEF, INFERENCE, JOB_SCRIPT, MPMD, NAMELIST, NEMO_DIR, NNEMO,
                      NNEMO_BRANCH, NNEMO_MIRROR, NNEMO_REPO, PREFIX, PROTOCOLS, REQUIRED_LINKS, RESTART_CONFIG, RESTART_LINK,
                      STALE_LINKS, aposteriori_dirs, experiment_paths, read_json, write_json)


def set_namelist(path, values, block='namrun'):
    """Set the uncommented `key = value` entries of the namelist `path` to `values` {key: value}, as launch.sh does with sed.

    A key without uncommented entry is added at the end of the namelist block `&<block>`. Raises if a key is found more
    than once, or is absent and the block is not found.
    """
    with open(path) as f:
        text = f.read()
    for key, value in values.items():
        text, n = re.subn(rf'^( *{re.escape(key)} *= *).*$', rf'\g<1>{value}', text, flags=re.MULTILINE)
        if n == 0:
            text, n = re.subn(rf'^(&{re.escape(block)}\b(?:.*\n)*?)/', rf'\g<1>   {key} = {value}\n/', text, count=1,
                              flags=re.MULTILINE)
        if n != 1:
            raise ValueError(f'{key} found {n} times in {path}')
    with open(path, 'w') as f:
        f.write(text)


def file_groups(path):
    """Output configuration [{id, output_freq, enabled, files}] of the <file_group> tags of the XIOS file_def `path`."""
    return [dict(id=g.get('id'), output_freq=g.get('output_freq'), enabled=g.get('enabled'),
                 files=[f.get('name_suffix') for f in g.iter('file')]) for g in ElementTree.parse(path).iter('file_group')]


def missing_inputs(run_dir, mpmd=True):
    """Paths read by the run of `run_dir` that do not exist : targets of RESTART_LINK and REQUIRED_LINKS, and the
    executables of jobs/mpmd.conf (relative to `run_dir`) if `mpmd`, ./nemo otherwise."""
    paths = [f'{run_dir}/{name}' for name in [RESTART_LINK, *REQUIRED_LINKS]]
    if not mpmd:
        paths.append(f'{run_dir}/nemo')
    else:
        with open(f'{run_dir}/{MPMD}') as f:
            for line in f:
                fields = line.split()
                if fields and not fields[0].startswith('#'):
                    paths.append(os.path.join(run_dir, fields[1]))
    return sorted({p for p in paths if not os.path.exists(p)})


def link(target, name):
    """Make `name` a symlink to `target`, replacing an existing link or file."""
    if os.path.lexists(name):
        os.remove(name)
    os.symlink(target, name)


def run(command, cwd=None, env=None):
    """Run `command` in `cwd` with the environment variables `env` added. Returns its stdout, exits with its stdout and
    stderr if it fails."""
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, env=env and {**os.environ, **env})
    if result.returncode != 0:
        sys.exit(f'FAILED ({result.returncode}) : {" ".join(command)}\n{result.stdout}\n{result.stderr}')
    return result.stdout


def mirror_env():
    """git settings, as environment variables, that clone NNEMO_REPO from NNEMO_MIRROR ; None if there is no mirror."""
    if not os.path.isdir(NNEMO_MIRROR):
        return None
    return {'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': f'url.file://{NNEMO_MIRROR}.insteadOf', 'GIT_CONFIG_VALUE_0': NNEMO_REPO}


def configure(run_dir, setup, restart, namelist, copy_restart=False, climatology=None):
    """Set up the cloned run template `run_dir` for one run: XIOS outputs of `setup` (EXPERIMENTS entry), restart
    `restart` as RESTART_LINK (a copy if `copy_restart`), STALE_LINKS removed, restart.config and the `namelist` values
    in namelist_cfg, and the forcing climatology linked to `climatology` if given. Returns the XIOS output groups."""
    if setup['file_def']:
        shutil.copyfile(f'{run_dir}/{setup["file_def"]}', f'{run_dir}/{FILE_DEF}')
    if copy_restart:
        if os.path.lexists(f'{run_dir}/{RESTART_LINK}'):
            os.remove(f'{run_dir}/{RESTART_LINK}')
        shutil.copyfile(restart, f'{run_dir}/{RESTART_LINK}')
    else:
        link(restart, f'{run_dir}/{RESTART_LINK}')
    for k in STALE_LINKS:
        if os.path.islink(f'{run_dir}/{k}'):
            os.remove(f'{run_dir}/{k}')
    if climatology:
        link(os.path.abspath(climatology), f'{run_dir}/{REQUIRED_LINKS[0]}')
    with open(f'{run_dir}/{RESTART_CONFIG}', 'w') as f:
        f.write(f'cn_ocerst_in={RESTART_LINK}\n')
    set_namelist(f'{run_dir}/{NAMELIST}', namelist)
    return file_groups(f'{run_dir}/{FILE_DEF}')


def launch(constraint, folder, experiment, nsteps, args):
    """Create the NEMO run `experiment` of the converted generation in `folder` (aposteriori/), and submit it on Jean-Zay
    unless `args.prepare_only`. Dry run if not `args.execute`."""
    setup, paths = EXPERIMENTS[experiment], experiment_paths(experiment)
    dest = f'{folder}/{paths["nemo_run"]}'
    run_dir = f'{dest}/{NEMO_DIR}'
    conversion = read_json(f'{folder}/{paths["conversion"]}')
    restart = os.path.abspath(f'{folder}/{paths["restart_1_4deg"]}')
    nn_it000 = round(float(conversion['time_counter'])) + 1
    namelist = {'cn_ocerst_in': f"'{RESTART_LINK}'", 'nn_it000': nn_it000, 'nn_itend': nn_it000 + nsteps - 1,
                **PROTOCOLS[setup['protocol']]['namelist']}
    name = f'aposteriori_{constraint}{setup["suffix"]}'
    sbatch = ['sbatch', f'--job-name={name}', f'--output={name}.out', *setup['sbatch'], JOB_SCRIPT]
    if args.prepare_only:
        source = (['cp', '-a', args.template, run_dir] if args.template else
                  ['git', 'clone', '--depth', '1', '--branch', args.branch, args.repo, dest])
    else:
        source = ['bash', NNEMO, dest, NNEMO_BRANCH]

    print(f'{constraint} ({experiment}, {setup["protocol"]} restart) : {run_dir}\n'
          f'  {shlex.join(source)}' + (f' (from {NNEMO_MIRROR})' if not args.prepare_only and mirror_env() else '') + '\n'
          + (f'  copy {setup["file_def"]} onto {FILE_DEF}\n' if setup['file_def'] else '') +
          f'  {"copy" if args.copy_restart else "link"} {RESTART_LINK} <- {restart}, remove {STALE_LINKS}\n'
          + (f'  link {REQUIRED_LINKS[0]} -> {args.climatology}\n' if args.prepare_only and args.climatology else '') +
          f'  {RESTART_CONFIG} : cn_ocerst_in={RESTART_LINK}, {NAMELIST} : {namelist}\n'
          + (f'  no submission, run NEMO in {run_dir} by hand (NEMO.md)' if args.prepare_only else
             f'  cd {run_dir} && {" ".join(sbatch)}'))
    if not args.execute:
        return

    if args.prepare_only:
        if args.template:
            os.makedirs(dest)
            shutil.copytree(args.template, run_dir, symlinks=True)
        else:
            print(run(source))
    else:
        print(run(source, env=mirror_env()))
    outputs = configure(run_dir, setup, restart, namelist, copy_restart=args.copy_restart,
                        climatology=args.climatology if args.prepare_only else None)

    record = dict(experiment=experiment, protocol=setup['protocol'], run_dir=run_dir, job_name=name, namelist=namelist,
                  outputs=outputs, nsteps=nsteps, restart=restart, created=time.strftime('%Y-%m-%d %H:%M:%S'))
    if args.prepare_only:
        missing = missing_inputs(run_dir, mpmd=False)
        if missing:
            print(f'  provide before running NEMO :\n    ' + '\n    '.join(missing))
        write_json(f'{folder}/{paths["launch"]}', dict(record, mode='prepare-only', job_id=None,
                                                       source=shlex.join(source)))
        return

    missing = missing_inputs(run_dir)
    if missing:
        sys.exit(f'{constraint} : not submitted (fix, then remove {dest} to start over), missing inputs of {run_dir} :\n  ' + '\n  '.join(missing))
    # jobs/launch.sh calls `module`, a shell function the job inherits from the submitting shell : submit from a login
    # shell, where it is defined, even when this script runs from a non-interactive ssh command.
    out = run(['bash', '-lc', shlex.join(sbatch)], cwd=run_dir)
    job = re.search(r'Submitted batch job (\d+)', out)
    write_json(f'{folder}/{paths["launch"]}', dict(record, mode='jean-zay', job_id=job and job.group(1),
                                                   sbatch=' '.join(sbatch), sbatch_output=out.strip()))


parser = argparse.ArgumentParser(description='Create (and on Jean-Zay submit) the NEMO runs of the converted generations')
parser.add_argument('--inference', default=INFERENCE, help='inference folder of the model, default from $OCEANDATA')
parser.add_argument('--prefix', default=PREFIX, help='sweep folder in the inference folder')
parser.add_argument('--constraints', nargs='*', default=None, help='constraints to launch, default all')
parser.add_argument('--experiment', default=DEFAULT_EXPERIMENT, choices=list(EXPERIMENTS), help='experiment to run')
parser.add_argument('--nsteps', type=int, default=None, help='number of time steps of the run, default that of the experiment')
parser.add_argument('--prepare-only', action='store_true', help='build the run directories without nnemo.sh nor sbatch')
parser.add_argument('--repo', default=NNEMO_REPO, help='--prepare-only: Dinonline repository (URL or local clone) to clone')
parser.add_argument('--branch', default=NNEMO_BRANCH, help='--prepare-only: branch of --repo')
parser.add_argument('--template', default=None, help='--prepare-only: restart0/ folder to copy instead of cloning --repo')
parser.add_argument('--climatology', default=None, help=f'--prepare-only: forcing file linked as {REQUIRED_LINKS[0]}')
parser.add_argument('--copy-restart', action='store_true', help=f'copy the 1/4° restart as {RESTART_LINK} instead of linking it')
parser.add_argument('--execute', '--submit', dest='execute', action='store_true', help='execute, dry run otherwise')
args = parser.parse_args()
if args.template and not os.path.isdir(args.template):
    sys.exit(f'--template {args.template} is not a folder')

paths = experiment_paths(args.experiment)
dirs = aposteriori_dirs(args.inference, args.prefix, required=paths['conversion'], constraints=args.constraints)
if not dirs:
    sys.exit(f'No {args.inference}/{args.prefix}/*/*/aposteriori/{paths["conversion"]}, run step 2 first')

nsteps = args.nsteps or EXPERIMENTS[args.experiment]['nsteps']
for constraint, folder in dirs.items():
    if os.path.exists(f'{folder}/{paths["launch"]}'):
        print(f'{constraint} : already launched ({folder}/{paths["launch"]}), skip')
    elif os.path.lexists(f'{folder}/{paths["nemo_run"]}'):
        print(f'{constraint} : {folder}/{paths["nemo_run"]} exists without {paths["launch"]}, check it by hand (remove it to start over), skip')
    else:
        launch(constraint, folder, args.experiment, nsteps, args)
