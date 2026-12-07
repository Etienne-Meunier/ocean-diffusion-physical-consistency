import webdataset as wds
from torch.utils.data import DataLoader
import types, tarfile, collections, io, torch
from torchvision import transforms
from tensordict.tensordict import TensorDict
import numpy as np
import os
import random
from TransformFields import TransformationPipeline
import re

# Copy of the `infos/` members of the training archive (scripts/export_normalisation_infos.py), read by `get_infos`
# when the archive is absent.
INFOS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'normalisation_infos.npz')
N_INFOS = 15  # {mean, std, mask, min, max} x {toce, soce, ssh}


def infos_arrays_from_tar(info_file):
    """The `infos/<feature>.<field>.npy` members of the training archive `info_file`, as raw numpy arrays keyed by
    `<feature>.<field>` (feature in mean, std, mask, min, max; field in toce, soce, ssh)."""
    tar = tarfile.open(info_file)
    arrays = {}
    while len(arrays) < N_INFOS:
        member = tar.next()
        if member.path.startswith('infos/'):
            arrays[member.name.replace('infos/', '').rsplit('.', 1)[0]] = np.load(io.BytesIO(tar.extractfile(member).read()))
    return arrays


def get_infos(info_file):
    """Normalisation statistics and land masks of the training set, as a TensorDict infos[feature][field] (float32,
    bool for the masks, a leading axis added to the ssh arrays) plus infos['shape'][field].

    Read from the training archive `info_file` when it exists, otherwise from the copy INFOS_FILE shipped with the
    code (identical arrays), so that un-normalising generated states does not need the archive.
    """
    if os.path.exists(info_file):
        print(f'Reading infos in {info_file}')
        arrays = infos_arrays_from_tar(info_file)
    else:
        print(f'Reading infos in {INFOS_FILE} ({info_file} not found)')
        with np.load(INFOS_FILE) as npz:
            arrays = {k: npz[k] for k in npz.files}

    infos = collections.defaultdict(dict)
    for name, data in arrays.items():
        feature, metric = name.split('.')
        if metric == 'ssh':
            data = data[None]
        infos[feature][metric] = torch.tensor(data, dtype=torch.bool if feature == 'mask' else torch.float32)

    infos['shape']['soce'] = infos['mask']['toce'].shape
    infos['shape']['toce'] = infos['mask']['soce'].shape
    infos['shape']['ssh'] = infos['mask']['ssh'].shape

    return TensorDict(infos, batch_size=[])

def strip_ext(sample):
    new_sample = {}
    for k, v in sample.items():
        if k.startswith("__"):
            new_sample[k] = v
        else:
            # remove extension like .npy
            new_key = re.sub(r"\.npy$", "", k)
            new_sample[new_key] = v
    return new_sample

def drop_meta(sample):
    return {k: v for k, v in sample.items() if not k.startswith("__")}

DATA_SEED = 0  # seed of the shuffled data batches drawn by the analysis scripts (Results/notebooks)


def get_dataloader(tar_file, transform=None, batch_size=5, shuffle=True, seed=None) :
    """
    Batches of the states of the webdataset `tar_file`, transformed by `transform` if given.
        shuffle : shuffle with a buffer of 1000 states
        seed : seed of the shuffle, fixes the order of the first pass over the returned dataloader only (later passes
               continue the same rng), None draws a new order each call
    """
    dataset = wds.WebDataset(tar_file).select(lambda x : 'infos' not in x['__key__'])

    if shuffle :
        # webdataset seeds its own shuffle rng from pid and time: the global `random.seed` has no effect on it.
        dataset=dataset.shuffle(1000, rng=None if seed is None else random.Random(seed))

    dataset = dataset.decode().map(strip_ext)
    dataset = dataset.map(lambda s: {k: s[k] for k in ["toce", "ssh", "soce"] if k in s})

    if transform is not None:
        composed = transforms.Compose([transform])
        dataset = dataset.map(composed)


    dl = DataLoader(dataset=dataset, batch_size=batch_size)

    if transform is not None:
        dl.get_transform = lambda : transform
        dl.get_data_shape = transform.get_output_shape
    return dl


if __name__ == '__main__' :
    from configs.base_config import *
    config = TrainingConfig()
    tr = TransformationPipeline(get_infos(config.data_file), config.fields, config.normalisation, device='mps')
    train_dataloader = get_dataloader(config.data_file, tr)

    idt = iter(train_dataloader)
    b = next(idt)
    print(f'{b.shape=}')