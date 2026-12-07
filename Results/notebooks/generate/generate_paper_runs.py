#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate every sampling run of the paper into the folders the a posteriori pipeline and the figure scripts read, with the
arguments of the paper (seed 0, 1000 sampling steps), loading the model once.

    python generate_paper_runs.py --dry-run                 # print the runs, their command and folder
    python generate_paper_runs.py                           # the paper groups (optimal, sweep)
    python generate_paper_runs.py --groups optimal          # only some groups

Groups and outputs, in `<model_path>/inference/` (each run in its own `<timestamp>/` folder, see `generate.generate`):
    optimal    optimal/{none, none_border0, zero_mean_border0, mean_density_border0,
               negative_grad_density_huber_insitu_border0_30}, batches of 16 (Figures 1, 2, 4, 5, 6, Table B1, the a
               posteriori runs, and eta = 0 of Figures 3, 8, C1: none_border0)
    sweep      sweep_negative_grad_density_huber_insitu_border0/negative_grad_density_huber_insitu_border0_<eta>, one per
               eta of SWEEP_ETAS, batches of 8 (Figures 3, 8, C1)
    potential  not in the paper, not run by default: the increasing density constraint on the potential density
               referenced at the surface (loss negative_grad_density_huber, eps 8.6e-8) instead of the in situ density,
               optimal/negative_grad_density_huber_border0_30 and its sweep
               sweep_negative_grad_density_huber_border0/negative_grad_density_huber_border0_<eta>

A run whose folder already holds a generation with the same loss and eta (args.json) is skipped, unless --force.
--batch and --inf_steps override the paper values, for tests only.
"""
from __init__ import PRP; import sys
sys.path.append(f'{PRP}/Diffusion_Model/')
sys.path.append(PRP)

import argparse
import json
import os
from glob import glob

C7 = 'negative_grad_density_huber_insitu'
C7_POTENTIAL = 'negative_grad_density_huber'
SWEEP_ETAS = [1, 3, 5, 7, 10, 30, 50, 60, 70, 80, 90, 100, 300]

RUNS = {
    'optimal': [dict(prefix='optimal', name='none', batch=16, projection='none'),
                dict(prefix='optimal', name='none_border0', batch=16),
                dict(prefix='optimal', name='zero_mean_border0', batch=16, loss='zero_mean', eta=0.1, eps=0.01, lbd0=1.,
                     constraint='TS'),
                dict(prefix='optimal', name='mean_density_border0', batch=16, loss='mean_density', eta=0.01, eps=0.02,
                     lbd0=1., constraint='C1'),
                dict(prefix='optimal', name=f'{C7}_border0_30', batch=16, loss=C7, eta=30., eps=8.2e-8, lbd0=1.,
                     constraint='C7_insitu')],
    'sweep': [dict(prefix=f'sweep_{C7}_border0', name=f'{C7}_border0_{eta:g}', batch=8, loss=C7, eta=float(eta), eps=8.2e-8,
                   lbd0=1., constraint='C7_insitu') for eta in SWEEP_ETAS],
    'potential': [dict(prefix='optimal', name=f'{C7_POTENTIAL}_border0_30', batch=16, loss=C7_POTENTIAL, eta=30., eps=8.6e-8,
                       lbd0=1., constraint='C7')]
                 + [dict(prefix=f'sweep_{C7_POTENTIAL}_border0', name=f'{C7_POTENTIAL}_border0_{eta:g}', batch=8,
                         loss=C7_POTENTIAL, eta=float(eta), eps=8.6e-8, lbd0=1., constraint='C7') for eta in SWEEP_ETAS],
}
PAPER_GROUPS = ['optimal', 'sweep']
DEFAULTS = dict(loss=None, eta=1e-3, eps='default', lbd0=0., projection='border_zero', constraint=None)


def command(run, model_path, inf_steps):
    """Equivalent `python Diffusion_Model/generate.py ...` command line of `run`."""
    words = ['python generate.py', f'--model_path {model_path}', f'--prefix {run["prefix"]}', f'--name {run["name"]}',
             f'--batch {run["batch"]}', f'--inf_steps {inf_steps}']
    if run['projection'] != DEFAULTS['projection']:
        words.append(f'--projection {run["projection"]}')
    if run['loss'] is not None:
        words += [f'--loss {run["loss"]}', f'--eta {run["eta"]:g}', f'--eps {run["eps"]:g}', f'--lbd0 {run["lbd0"]:g}']
    return ' '.join(words)


def done(run, out_dir):
    """Folder of an existing generation of `run` in `out_dir` (same loss, batch and eta in its args.json), None if there is none."""
    for path in sorted(glob(f'{out_dir}/{run["name"]}/*/args.json')):
        if not os.path.exists(f'{os.path.dirname(path)}/generated.npy'):
            continue
        with open(path) as f:
            args = json.load(f)
        if (args.get('loss') == run['loss'] and args.get('batch') == run['batch']
                and (run['loss'] is None or float(args.get('eta')) == run['eta'])):
            return os.path.dirname(path)
    return None


def main():
    """Parse the arguments, then generate (or print) the runs of the selected groups."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_path', default=f'{os.environ.get("OCEANDATA", "")}/models/dino-fusion/tav0h83b',
                        help='path of the trained diffuser model, default $OCEANDATA/models/dino-fusion/tav0h83b')
    parser.add_argument('--groups', nargs='+', choices=list(RUNS), default=PAPER_GROUPS,
                        help=f'groups of runs, default {" ".join(PAPER_GROUPS)}')
    parser.add_argument('--inf_steps', type=int, default=1000, help='sampling steps (1000 in the paper)')
    parser.add_argument('--batch', type=int, default=None, help='override the batch size of every run (tests only)')
    parser.add_argument('--force', action='store_true', help='generate again the runs that already have a generation')
    parser.add_argument('--dry-run', action='store_true', help='print the runs without generating')
    args = parser.parse_args()

    runs = [DEFAULTS | run | ({'batch': args.batch} if args.batch else {}) for g in args.groups for run in RUNS[g]]
    todo = []
    for run in runs:
        out_dir = f'{args.model_path}/inference/{run["prefix"]}'
        existing = done(run, out_dir)
        state = f'exists ({existing}), skip' if existing and not args.force else 'to generate'
        print(f'{run["prefix"]}/{run["name"]}' + (f' eta {run["eta"]:g}' if run['loss'] else '') + f' : {state}\n'
              f'    {command(run, args.model_path, args.inf_steps)}')
        if state == 'to generate':
            todo.append((run, out_dir))
    if args.dry_run or not todo:
        return

    from accelerate import Accelerator
    from configs.base_config import TrainingConfig
    from generate import generate
    from pipelines.pipeline_tensor import DDPMPipeline_Tensor
    from pipelines.State import Observer

    device = Accelerator().device
    print(f'Device : {device}, model : {args.model_path}')
    pipeline = DDPMPipeline_Tensor.from_pretrained(args.model_path).to(device)
    pipeline.scheduler.set_timesteps(args.inf_steps)
    observer = Observer('data', TrainingConfig(), device=device)
    for i, (run, out_dir) in enumerate(todo):
        print(f'[{i + 1}/{len(todo)}] {run["prefix"]}/{run["name"]}')
        info = dict(model_path=args.model_path, prefix=run['prefix'])
        if run['constraint']:
            info['constraint'] = run['constraint']
        generate(pipeline, observer, out_dir, loss=run['loss'], eps=run['eps'], batch=run['batch'], eta=run['eta'],
                 projection=run['projection'], seed=0, lbd0=run['lbd0'], info=info, name=run['name'])


if __name__ == '__main__':
    main()
