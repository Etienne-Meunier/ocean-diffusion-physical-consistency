# Data

All data lives under one root folder, `$OCEANDATA`, filled from two Zenodo records.

| File | Zenodo record | Size, MD5 | Needed for |
|---|---|---|---|
| `oceandata_required.zip`: reference grids, trained model, every sampling run of the paper and its median member | [10.5281/zenodo.24863110](https://doi.org/10.5281/zenodo.24863110) | 1.32 GB (1.4 GB unpacked), `4c89d6d4a72122b40b4edaa1b9f1466d` | everything |
| `dino_1_4_degree_coarse_240125.tar`: the 1800 training states (T, S on 36 levels, SSH) and their normalisation statistics | [10.5281/zenodo.17397805](https://doi.org/10.5281/zenodo.17397805) | 6.49 GB, `d1da7bdf17d8f71336f619319fdd3dae` | training, a posteriori steps 0 and 1 |
| `emp_climatology_1_4deg.nc`: evaporation minus precipitation forcing of the 1/4° NEMO runs | [10.5281/zenodo.17397805](https://doi.org/10.5281/zenodo.17397805) | 0.56 GB, `cfbd54cc78e3e8313ef134fdef30196e` | NEMO runs (a posteriori step 3) |

The other files of record 17397805 belong to an earlier workshop paper and are not used here.

## Downloading

```bash
export OCEANDATA=/path/to/oceandata

# data archive (always)
curl -L -o oceandata_required.zip https://zenodo.org/records/24863110/files/oceandata_required.zip?download=1
python scripts/unpack_data.py oceandata_required.zip

# training dataset (only to retrain, or for a posteriori steps 0 and 1): keep the .tar, do not extract
mkdir -p $OCEANDATA/Dino-Fusion
curl -L -o $OCEANDATA/Dino-Fusion/dino_1_4_degree_coarse_240125.tar \
    https://zenodo.org/records/17397805/files/dino_1_4_degree_coarse_240125.tar?download=1

# forcing climatology (only to run NEMO, passed to 3_launch_nemo.py --climatology)
curl -L -o $OCEANDATA/emp_climatology_1_4deg.nc https://zenodo.org/records/17397805/files/emp_climatology_1_4deg.nc?download=1
```

Check each file with `md5sum` (macOS: `md5`) against the table above.

## Unpacking the archive

Each sampling run is stored as a nested zip (`<folder>/<run>.zip`). `scripts/unpack_data.py` (standard library only):

- extracts the archive into `$OCEANDATA` (or `--dest DIR`);
- extracts each nested zip in place, then deletes it (`--keep-inner` keeps them).

Equivalent shell commands (as on the Zenodo page):

```bash
unzip oceandata_required.zip -d $OCEANDATA
cd $OCEANDATA && find . -name '*.zip' -execdir unzip -q {} \; -delete
```

## Content of `oceandata_required.zip`

Paths relative to `$OCEANDATA`, `<INF>` = `models/dino-fusion/tav0h83b/inference`, uncompressed sizes.

| What | Path | Size |
|---|---|---|
| 1° grid and restart template (generated states, a priori figures, input of step 2) | `Dino-Fusion-Data/Restart-format/1deg_restart/{domain_cfg_out.nc, mesh_mask.nc, namelist_cfg, DINO_00000002_restart.nc}` | 36 MB |
| 1/4° grid and spun-up restart (target of step 2, a posteriori figures) | `Dino-Fusion-Data/Restart-format/restart25_arch/{domain_cfg_out.nc, mesh_mask.nc, namelist_cfg, DINO_10800000_restart.nc}` | 655 MB |
| Trained model (diffusers pipeline) | `models/dino-fusion/tav0h83b/{model_index.json, scheduler/, unet/}` | 27 MB |
| Paper runs, batches of 16 | `<INF>/optimal/{data, none, none_border0, zero_mean_border0, mean_density_border0, negative_grad_density_huber_insitu_border0_30}/<timestamp>/` | |
| Eta sweep of the increasing density constraint, batches of 8 (eta = 1, 3, 5, 7, 10, 30, 50, 60, 70, 80, 90, 100, 300) | `<INF>/sweep_negative_grad_density_huber_insitu_border0/negative_grad_density_huber_insitu_border0_<eta>/<timestamp>/` | |
| Extra, not in the paper: the same constraint on potential density sigma_0 (loss `negative_grad_density_huber`, group `potential` of `generate_paper_runs.py`), eta = 30 and its sweep | `<INF>/optimal/negative_grad_density_huber_border0_30/`, `<INF>/sweep_negative_grad_density_huber_border0/` | |
| All runs above | | 0.75 GB |

Each run folder `<timestamp>/` (`ddmmyy-HHMMSS`) holds:

| File | Content |
|---|---|
| `args.json` | sampling arguments (loss, eta, eps, batch, seed, projection, steps). Its `model_path` is not read by any script. |
| `generated.npy` | normalised states, float32 (member, 37, 208, 64): T and S on 18 of the 36 levels, SSH, zero padding |
| `states.npy` (`data` run only, instead of `generated.npy`) | the 16 training states of the a posteriori reference run (step 0) |
| `lbd.npy` | final dual variables (constrained runs) |
| `aposteriori/selection.json` | median member chosen by step 1: index, generation folder |
| `aposteriori/{toce,soce,ssh}.npy` | its un-normalised fields on 36 levels: input of step 2 |

## Not distributed

| What | Why / how to get it |
|---|---|
| Training dataset | separate record (above). Other scripts use `Diffusion_Model/data/normalisation_infos.npz` instead (bit-identical statistics; `scripts/export_normalisation_infos.py` rewrites it). |
| Step 2 restarts (`restart_1deg_minimal.nc`, `restart_1_4deg_minimal.nc`, `conversion_minimal.json`, 0.26 GB per run) | rebuilt by step 2, identical to the paper (checked on `optimal/none`) |
| NEMO runs of steps 3 and 4 (`launch_<experiment>.json`, run directories, `results_<experiment>/`), about 76 GB | rerun NEMO ([NEMO.md](NEMO.md)); needed for Figures 7 to 11 |
| `clean/` folders (un-normalised copies) | written by `generate.py`, read by no script |

## Small data files in the repository

| File | Use |
|---|---|
| `Diffusion_Model/data/normalisation_infos.npz` | normalisation statistics and land masks of the training set (7 kB) |
| `Results/analysis_scripts/mean_density_train.txt`, `mean_density_train_strided.txt` | mean density profile of the training set (read by `pipelines/losses.py` and the mean density constraint) |
| `Results/analysis_scripts/data/DINO_1deg_mesh_mask_david_renamed.nc` | 1° mesh mask of `pipelines/State.py` and of the median selection |
