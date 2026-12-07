#!/usr/bin/env python3
"""Write `Diffusion_Model/data/normalisation_infos.npz`, the copy of the `infos/` members (per-level mean, std, min,
max and land mask of toce, soce, ssh) of the training archive `$OCEANDATA/Dino-Fusion/dino_1_4_degree_coarse_240125.tar`.

`DataLoader.get_infos` reads this file when the archive is absent, so that the figures and the a posteriori steps that
only un-normalise generated states run without the 6.5 GB archive. The arrays are stored unchanged (same dtype and
values) in a compressed npz. Run in the `diffusion` environment:
`python scripts/export_normalisation_infos.py [archive]`.
"""
import sys
from pathlib import Path

import numpy as np

PRP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PRP / 'Diffusion_Model'), str(PRP)]

from configs.base_config import TrainingConfig  # noqa: E402
from DataLoader import INFOS_FILE, infos_arrays_from_tar  # noqa: E402


def main():
    """Read the infos of the archive given on the command line (default: the training configuration's) and save them."""
    archive = sys.argv[1] if len(sys.argv) > 1 else TrainingConfig().data_file
    arrays = infos_arrays_from_tar(archive)
    Path(INFOS_FILE).parent.mkdir(exist_ok=True)
    np.savez_compressed(INFOS_FILE, **arrays)
    print(f'Saved {INFOS_FILE}: ' + ', '.join(f'{k} {v.dtype}{v.shape}' for k, v in sorted(arrays.items())))


if __name__ == '__main__':
    main()
