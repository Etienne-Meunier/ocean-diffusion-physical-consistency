#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data batch and median-member criterion of the a posteriori steps 0 and 1.

`batch` is the reference data batch: the first BATCH_SIZE states of the shuffle of the training archive seeded with
DATA_SEED (normalised, as the generations). The median member of a batch of states is the upper median
(`median_member`) of the unweighted RMSE (`rmse`) of the volume-weighted zonal sigma_0 section of each member
(`zonal_sections`, 1° mesh mask MASK_FILE) to the batch-mean section of `batch`.
"""
from __init__ import PRP; import sys
sys.path += [f'{PRP}/Diffusion_Model/', f'{PRP}/Results/analysis_scripts/', PRP]

import json
import os
from datetime import datetime
from glob import glob

import numpy as np
import torch
import xarray as xr

from configs.base_config import TrainingConfig
from DataLoader import DATA_SEED, get_dataloader, get_infos
from TransformFields import TransformationPipeline
from pipelines.State import Observer
from metrics import get_density_at_surface

BATCH_SIZE = 200
MASK_FILE = f'{PRP}/Results/analysis_scripts/data/DINO_1deg_mesh_mask_david_renamed.nc'


def generation_dirs(prefix, inference):
    """Folder ``<inference>/<prefix>/<constraint>/<timestamp>/`` holding the generated.npy of every run, keyed by
    constraint. A run with several timestamps prints an error and keeps the latest."""
    dirs = {}
    for run_dir in sorted(glob(f'{inference}/{prefix}/*/')):
        constraint = os.path.basename(os.path.normpath(run_dir))
        versions = sorted(glob(f'{run_dir}/*/generated.npy'),
                          key=lambda v: datetime.strptime(os.path.basename(os.path.dirname(v)), '%d%m%y-%H%M%S'))
        if not versions:
            continue
        if len(versions) > 1:
            print(f'ERROR : {prefix}/{constraint} has {len(versions)} versions, keeping the latest')
        dirs[constraint] = os.path.dirname(versions[-1])
    return dirs


def load_generations(prefix, inference):
    """Generation (normalised tensor) and args.json of every run of `generation_dirs`, as two dicts keyed by constraint."""
    gens, args = {}, {}
    for constraint, path in generation_dirs(prefix, inference).items():
        gens[constraint] = torch.from_numpy(np.load(f'{path}/generated.npy'))
        with open(f'{path}/args.json') as f:
            args[constraint] = json.load(f)
    return gens, args


def load_mask():
    """The 1° DINO mesh mask MASK_FILE with dimensions renamed to (depth, nav_lat, nav_lon)."""
    file_mask_LR = xr.open_dataset(MASK_FILE).sel(time_counter=0)
    return file_mask_LR.rename({'nav_lev': 'depth', 'y': 'nav_lat', 'x': 'nav_lon'})


def compute_density(fields, file_mask_LR):
    """Potential density referenced at the surface, (batch, depth, nav_lat, nav_lon), of unnormalised 'toce', 'soce'."""
    bsize = fields['soce'].shape[0]
    data = file_mask_LR.e3t_0.copy().expand_dims({'batch': bsize})
    soce, toce, tmask = data.copy(), data.copy(), data.copy()
    soce[:] = np.asarray(fields['soce'])
    toce[:] = np.asarray(fields['toce'])
    tmask[:] = np.repeat(file_mask_LR.tmask.values[None], bsize, 0)
    return get_density_at_surface(toce, soce, tmask)


def zonal_sections(x, file_mask_LR):
    """Volume-weighted zonal mean of sigma_0 of a normalised batch x, (batch, depth - 1, nav_lat), last (land) level
    dropped."""
    fields = {k: v.detach().cpu().numpy() for k, v in observer.unnormalized(x).items()}
    volume = (file_mask_LR.e1t * file_mask_LR.e2t * file_mask_LR.e3t_0 * file_mask_LR.tmask).squeeze()
    volume = volume.transpose('depth', 'nav_lat', 'nav_lon')
    section = (compute_density(fields, file_mask_LR) * volume).sum('nav_lon') / volume.sum('nav_lon')
    return (section.transpose('batch', 'depth', 'nav_lat')[:, :-1] - 1000).values


def rmse(sections, reference):
    """Unweighted RMSE of each section (b, z, y) to `reference` (z, y), over the cells that are ocean in both."""
    return np.sqrt(np.nanmean((sections - reference[None]) ** 2, axis=(1, 2)))


def median_member(errors):
    """Index of the member at the median of `errors`, the upper median for an even batch."""
    return int(np.argsort(errors)[len(errors) // 2])


config = TrainingConfig()
transform = TransformationPipeline(get_infos(config.data_file), config.fields, config.normalisation, device='cpu')
observer = Observer('data', config, device='cpu')
batch = next(iter(get_dataloader(config.data_file, transform, batch_size=BATCH_SIZE, shuffle=True, seed=DATA_SEED)))
