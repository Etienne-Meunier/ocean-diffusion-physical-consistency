#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sweep of eta for the increasing density loss on the in situ density step negative_grad_density_huber_insitu
(`Diffusion_Model/pipelines/losses.py`), raw mode, eps = eps_data (8.2e-8), lbd0 = 1, BorderZero, as the optimal runs.
`--loss negative_grad_density_huber` gives the sweep on the potential density step instead (not in the paper).
The eta values are given on the command line so that the runs can be launched one at a time
(`generate_paper_runs.py --groups sweep` generates them all).
Outputs of `generate` in {model_path}/inference/{prefix}/<loss>_border0_<eta>/{time}/, eta in args.json, so that the
sweep folder {prefix} (default sweep_<loss>_border0) goes through the a posteriori pipeline with
`1_select_median.py --prefix {prefix}`.
"""
from __init__ import PRP; import sys
sys.path.append(f'{PRP}/Diffusion_Model/')
sys.path.append(PRP)

import os
import argparse
from accelerate import Accelerator
from configs.base_config import TrainingConfig
from pipelines.pipeline_tensor import DDPMPipeline_Tensor
from pipelines.State import Observer
from generate import generate
from pipelines.losses import eps_data


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--eta', type=float, nargs='+', required=True)
parser.add_argument('--batch', type=int, default=8)
parser.add_argument('--loss', choices=['negative_grad_density_huber_insitu', 'negative_grad_density_huber'],
                    default='negative_grad_density_huber_insitu')
parser.add_argument('--prefix', type=str, default=None, help='sweep folder, default sweep_<loss>_border0')
parser.add_argument('--model_path', type=str, default=f'{os.environ.get("OCEANDATA", "")}/models/dino-fusion/tav0h83b',
                    help='path of the trained diffuser model')
args = parser.parse_args()

model_path = args.model_path
loss = args.loss
prefix = args.prefix or f'sweep_{loss}_border0'
constraint = 'C7_insitu' if loss == 'negative_grad_density_huber_insitu' else 'C7'
volume_weighted = False
inf_steps = 1000
lbd0 = 1.0
eps = eps_data[volume_weighted][loss]

device = Accelerator().device
pipeline = DDPMPipeline_Tensor.from_pretrained(model_path).to(device)
pipeline.scheduler.set_timesteps(inf_steps)
observer = Observer('data', TrainingConfig(), device=device)

for i, eta in enumerate(args.eta) :
    print(f'[{i + 1}/{len(args.eta)}] loss={loss} eps={eps} eta={eta} lbd0={lbd0}')
    generate(pipeline, observer, f'{model_path}/inference/{prefix}', loss=loss, volume_weighted=volume_weighted,
             eps=eps, eta=eta, lbd0=lbd0, batch=args.batch, projection='border_zero',
             info=dict(model_path=model_path, prefix=prefix, constraint=constraint),
             name=f'{loss}_border0_{eta:g}')
