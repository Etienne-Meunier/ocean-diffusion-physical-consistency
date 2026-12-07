#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 : select the median member of every generation of the sweep (--prefix, default settings.py PREFIX, i.e.
PAPER_PREFIX or 'optimal'; RUN from PAPER_RUN), and of the batch of training states of step 0 (DATA_RUN) if there is
one, with the criterion of `selection.py`, and export it for the conversion to a NEMO restart. The eta sweep of
`generate/4_generate_huber_sweep.py` (`sweep_<constraint>/<constraint>_<eta>/<timestamp>/`) is a sweep like the others:
`--prefix sweep_negative_grad_density_huber_insitu_border0`.

    python 1_select_median.py [--prefix <sweep>] [--constraints ...] [--force]

Outputs in <generation folder>/aposteriori/ :
    {toce,soce,ssh}.npy  un-normalised median member, shapes (1, 36, 199, 62) and (1, 1, 199, 62)
    selection.json       member index, RMSEs, source generation and its args.json, model, and the eta of a constrained
                         generation (args.json with a loss)
A generation already converted (conversion record of any protocol) is skipped, unless --force. A generation with a NEMO
run (launch*.json or nemo_run* of any experiment) is always skipped, so that its runs stay traceable to this selection.
A generation with a NaN or inf value, or a non-finite RMSE, is reported and not exported, and the script then exits
with status 1.
"""
from __init__ import PRP; import sys
sys.path.append(f'{PRP}/Diffusion_Model/')

import argparse
import json
import os
import time
from glob import glob
import numpy as np
import torch
from selection import batch, generation_dirs, load_generations, load_mask, median_member, observer, rmse, zonal_sections
from post_processing import save_clean
from settings import (APOSTERIORI, DATA_RUN, DATA_STATES, INFERENCE, LAUNCH, MODEL_REL, NEMO_RUN, PREFIX, PROTOCOLS, RUN,
                      SELECTION, timestamp, write_json)

CRITERION = ('upper median of the unweighted RMSE of the volume-weighted zonal sigma_0 section of each member to the '
             'batch-mean section of a data batch (selection.py)')

parser = argparse.ArgumentParser(description='Export the median member of every generation of the sweep')
parser.add_argument('--prefix', default=PREFIX, help='sweep folder in the inference folder, default PAPER_PREFIX or optimal')
parser.add_argument('--force', action='store_true', help='overwrite the selection of generations already converted (refused once launched)')
parser.add_argument('--constraints', nargs='*', default=None, help='constraints (and DATA_RUN) to select, default all')
args = parser.parse_args()

file_mask_LR = load_mask()
data_mean = np.nanmean(zonal_sections(batch, file_mask_LR), axis=0)
dirs = generation_dirs(args.prefix, INFERENCE)
runs, runs_args = load_generations(args.prefix, INFERENCE)
data_states = glob(f'{INFERENCE}/{args.prefix}/{DATA_RUN}/*/{DATA_STATES}')
if data_states:
    dirs[DATA_RUN] = max((os.path.dirname(p) for p in data_states), key=timestamp)
    runs[DATA_RUN] = torch.from_numpy(np.load(f'{dirs[DATA_RUN]}/{DATA_STATES}'))
    with open(f'{dirs[DATA_RUN]}/args.json') as f:
        runs_args[DATA_RUN] = json.load(f)

failed = []
for constraint, x in runs.items():
    if args.constraints is not None and constraint not in args.constraints:
        continue
    out = f'{dirs[constraint]}/{APOSTERIORI}'
    launched = glob(f'{out}/{os.path.splitext(LAUNCH)[0]}*.json') + glob(f'{out}/{NEMO_RUN}*')
    if launched:
        print(f'{constraint} : {", ".join(map(os.path.basename, launched))} in {out}, the runs come from this selection, skip')
        continue
    done = [p['conversion'] for p in PROTOCOLS.values() if os.path.exists(f'{out}/{p["conversion"]}')]
    if done and not args.force:
        print(f'{constraint} : {", ".join(done)} in {out}, skip (--force to overwrite the selection)')
        continue
    errors = rmse(zonal_sections(x, file_mask_LR), data_mean)
    bad_members = np.flatnonzero(~torch.isfinite(x).flatten(1).all(1).cpu().numpy()).tolist()
    bad_errors = np.flatnonzero(~np.isfinite(errors)).tolist()
    if bad_members or bad_errors:
        print(f'!!!!! {constraint} ({dirs[constraint]}) : NaN or inf values in members {bad_members}, non-finite RMSE of '
              f'members {bad_errors}, NOTHING SELECTED !!!!!')
        failed.append(constraint)
        continue
    m = median_member(errors)
    print(f'{constraint} : median member {m} / {len(errors)}, RMSE {errors[m]:.3f} (mean {errors.mean():.3f})')

    gen_args = runs_args[constraint]
    # generate.py writes its default eta in the args.json of the unconstrained runs too
    eta = {'eta': float(gen_args['eta'])} if gen_args.get('loss') and 'eta' in gen_args else {}
    save_clean(x[m:m + 1], out, observer.normalizer)
    write_json(f'{out}/{SELECTION}', dict(
        constraint=constraint, **eta, member=m, rmse=float(errors[m]), rmse_mean=float(errors.mean()), rmse_members=errors.tolist(),
        criterion=CRITERION, data_batch_size=len(batch), model=RUN, model_rel=MODEL_REL, prefix=args.prefix,
        generation_rel=os.path.relpath(dirs[constraint], os.environ['OCEANDATA']), generation_args=gen_args,
        created=time.strftime('%Y-%m-%d %H:%M:%S')))

if failed:
    sys.exit(f'No selection for {", ".join(failed)}')
