# DINO-Fusion: physically constrained diffusion sampling of ocean states (JAMES 2026)

Code to reproduce the figures and tables of the paper.

- **Model**: a diffusion model trained on states (T, S, SSH) of the 1° DINO configuration of NEMO.
- **Sampling**: unconstrained, or with physical constraints imposed by a primal-dual scheme (increasing in situ density with depth, basin mean T and S, mean density profile).
- **Evaluation a priori**: stratification, water masses, T-S distributions of the generated states.
- **Evaluation a posteriori**: 1/4° DINO runs of NEMO started from the generated states (drift, overturning, mixed layer depth, over two months to two years).

Documentation:

- [DATA.md](DATA.md): the two Zenodo downloads and their content.
- [FIGURES.md](FIGURES.md): every figure and table, its script, the runs it reads, how it is computed. PNG copies in `paper_figures/`.
- [NEMO.md](NEMO.md): running the a posteriori NEMO simulations.

New samplings or NEMO runs are not bit-identical to the paper (hardware, library versions). Figures made from the distributed runs are.

## Contents

1. [Installation](#installation)
2. [Quick start: figures from the distributed data](#quick-start-figures-from-the-distributed-data)
3. [Regenerating the a posteriori runs (NEMO)](#regenerating-the-a-posteriori-runs-nemo)
4. [Retraining and resampling (optional)](#retraining-and-resampling-optional)
5. [Repository layout](#repository-layout)

## Installation

```bash
conda env create -f Diffusion_Model/diffusion-env.yml                      # `diffusion`: training, sampling, figures, a posteriori steps 0, 1, 3, 4
conda env create -f Results/a_posteriori/dinostics/environment_dino.yml    # `dinostics`: restart conversion (a posteriori step 2)
export OCEANDATA=/path/to/oceandata                                        # data root, read by every script
```

The a posteriori runs also need NEMO 4.2 (DINO configuration), XIOS 2 and MPI: see [NEMO.md](NEMO.md).

## Quick start: figures from the distributed data

**1. Download and unpack the data archive** (1.32 GB, Zenodo [10.5281/zenodo.24863110](https://doi.org/10.5281/zenodo.24863110)):

```bash
curl -L -o oceandata_required.zip https://zenodo.org/records/24863110/files/oceandata_required.zip?download=1
md5sum oceandata_required.zip                  # 4c89d6d4a72122b40b4edaa1b9f1466d  (macOS: md5)
python scripts/unpack_data.py oceandata_required.zip
```

This fills `$OCEANDATA` with:

```
Dino-Fusion-Data/Restart-format/1deg_restart/                        1° reference grid, restart template
Dino-Fusion-Data/Restart-format/restart25_arch/                      1/4° reference grid, spun-up restart
models/dino-fusion/tav0h83b/                                         trained model
models/dino-fusion/tav0h83b/inference/<prefix>/<run>/<timestamp>/    sampling runs, median members in aposteriori/
```

**2. Make the a priori figures and Table B1** (`diffusion` env):

```bash
cd Results/figures
python make_all.py fig01_fields fig02_density_unconstrained fig03_constraint_strength fig04_density_constraints \
    fig05_n2_sections fig06_state figB1_boxes tabB1_scores figC1_ts_histograms
```

- Output: `Results/figures/output/` (or `$PAPER_FIGURES`).
- Each script also runs alone: `python fig05_n2_sections.py`.
- Figures 7 to 11 need NEMO outputs, which are not distributed: see the next section.

| Figure / table | Script (`Results/figures/`) | Needs |
|---|---|---|
| Figures 1 to 6 | `fig01_fields.py` ... `fig06_state.py` | archive only |
| Figure 7 | `fig07_drift_spatial.py` | NEMO `daily_2m_minimal` |
| Figure 8 | `fig08_drift_vs_n2_error.py` | NEMO `daily_2w_minimal` (sweep) |
| Figure 9 | `fig09_density_aposteriori.py` | NEMO `daily_2m_minimal`, `weekly_2y_minimal` |
| Figure 10 | `fig10_amoc.py` | NEMO `daily_2m_minimal`, `weekly_2y_minimal` |
| Figure 11 | `fig11_mld.py` (\|latitude\| >= 45°; `--all-latitudes` adds a version not in the paper) | NEMO `weekly_2y_minimal` |
| Table A1 | none (by hand, from `generate_paper_runs.py` and each `args.json`) | |
| Figure B1, Table B1, Figure C1 | `figB1_boxes.py`, `tabB1_scores.py`, `figC1_ts_histograms.py` | archive only |

Run selection:

- Scripts read the latest `<timestamp>/` of each run folder.
- `PAPER_RUN` (default `tav0h83b`): model folder under `models/dino-fusion/`.
- `PAPER_DENSITY_RUN`, `PAPER_SWEEP`: increasing density run and eta sweep shown (FIGURES.md).

## Regenerating the a posteriori runs (NEMO)

Starting point: the archive holds the median member of each run (`aposteriori/selection.json`, `{toce,soce,ssh}.npy`), selected by step 1. Steps 2 to 4 of `Results/notebooks/a_posteriori/` go from there:

| Step | What | Env |
|---|---|---|
| 2 | `2_convert_restart.py`: median member to 1° then 1/4° NEMO restart (0.26 GB per run) | `dinostics` |
| 3 | `3_launch_nemo.py`: NEMO run directory per run and experiment (template, namelist, restart and forcing links) | `diffusion` |
| | run NEMO in each directory ([NEMO.md](NEMO.md)) | |
| 4 | `4_collect_run.py`: move the outputs to `aposteriori/results_<experiment>/` | `diffusion` |

Each step writes in `<run>/<timestamp>/aposteriori/` and skips what is already done. NEMO experiments of the paper:

| Experiment | Length, output | Figures |
|---|---|---|
| `daily_2m_minimal` | 2 months, daily means | 7, 9, 10 |
| `weekly_2y_minimal` | 2 years, weekly means | 9, 10, 11 |
| `daily_2w_minimal` | 2 weeks, daily means | 8 |

**Forcing climatology** (0.56 GB, Zenodo [10.5281/zenodo.17397805](https://doi.org/10.5281/zenodo.17397805)):

```bash
CLIM=$OCEANDATA/emp_climatology_1_4deg.nc
curl -L -o $CLIM https://zenodo.org/records/17397805/files/emp_climatology_1_4deg.nc?download=1    # md5 cfbd54cc78e3e8313ef134fdef30196e
```

**Steps 2 to 4:**

```bash
cd Results/notebooks/a_posteriori
SWEEP=sweep_negative_grad_density_huber_insitu_border0
RUNS="data none negative_grad_density_huber_insitu_border0_30 zero_mean_border0"

# step 2: restarts
conda activate dinostics
python 2_convert_restart.py --prefix optimal --constraints $RUNS none_border0
python 2_convert_restart.py --prefix $SWEEP

# step 3: run directories <run>/<timestamp>/aposteriori/nemo_run_<experiment>/restart0 (without --execute: dry run)
conda activate diffusion
for EXP in daily_2m_minimal weekly_2y_minimal; do
    python 3_launch_nemo.py --prefix optimal --constraints $RUNS --experiment $EXP --prepare-only --climatology $CLIM --execute
done
python 3_launch_nemo.py --prefix $SWEEP --experiment daily_2w_minimal --prepare-only --climatology $CLIM --execute
python 3_launch_nemo.py --prefix optimal --constraints none_border0 --experiment daily_2w_minimal --prepare-only --climatology $CLIM --execute

# run NEMO in each run directory (NEMO.md)

# step 4: collect (without --run: dry run)
python 4_collect_run.py --prefix optimal --constraints $RUNS --experiment daily_2m_minimal --external --run
python 4_collect_run.py --prefix optimal --constraints $RUNS --experiment weekly_2y_minimal --external --run
python 4_collect_run.py --prefix $SWEEP --experiment daily_2w_minimal --external --run
python 4_collect_run.py --prefix optimal --constraints none_border0 --experiment daily_2w_minimal --external --run
```

Notes:

- The run template (branch `diffusion` of Dinonline) ships NEMO executables built for Jean-Zay only. Elsewhere, build NEMO 4.2 with the DINO configuration and put it as `./nemo` in each run directory ([NEMO.md](NEMO.md)).

**A posteriori figures:**

```bash
cd Results/figures
python make_all.py fig07_drift_spatial fig08_drift_vs_n2_error fig09_density_aposteriori fig10_amoc fig11_mld
```

Runs without collected outputs are skipped with a warning.

## Retraining and resampling (optional)

The archive already holds the trained model and every sampling run. Start from the first step you want to redo; each writes the folders the next steps look for (only timestamps differ).

| Step | Needs the training dataset |
|---|---|
| 1. Training | yes |
| 2. Sampling | no |
| 3. A posteriori steps 0 and 1 (data batch, median selection) | yes |
| 4. A posteriori steps 2 to 4, figures | no (previous section) |

**Training dataset** (6.49 GB, Zenodo [10.5281/zenodo.17397805](https://doi.org/10.5281/zenodo.17397805)), kept as a `.tar`, not extracted:

```bash
mkdir -p $OCEANDATA/Dino-Fusion
curl -L -o $OCEANDATA/Dino-Fusion/dino_1_4_degree_coarse_240125.tar \
    https://zenodo.org/records/17397805/files/dino_1_4_degree_coarse_240125.tar?download=1
md5sum $OCEANDATA/Dino-Fusion/dino_1_4_degree_coarse_240125.tar     # d1da7bdf17d8f71336f619319fdd3dae
```

### 1. Training

```bash
cd Diffusion_Model/train
python train.py          # configuration: Diffusion_Model/configs/base_config.py
```

- `3-std` normalisation, logging to Weights & Biases (wandb login needed).
- Saves the diffusers pipeline every `generation_frequency` epochs in `diffModel_experiences/<wandb run id>/` at the repository root.
- To use it: copy that folder to `$OCEANDATA/models/dino-fusion/<id>/`, then pass `--model_path` to the sampling and `PAPER_RUN=<id>` to the a posteriori steps and figures. The paper model is `tav0h83b`.

### 2. Sampling

```bash
cd Results/notebooks/generate
python generate_paper_runs.py --dry-run      # list runs, equivalent generate.py commands, folders
python generate_paper_runs.py                # groups optimal and sweep (seed 0, 1000 steps), model loaded once
python generate_paper_runs.py --groups optimal sweep --model_path $OCEANDATA/models/dino-fusion/tav0h83b
```

- Writes `<model>/inference/<prefix>/<run>/<ddmmyy-HHMMSS>/` with `generated.npy` (normalised), `lbd.npy` (dual variables), `args.json`, `clean/` (un-normalised).
- Skips a run that already has a generation with the same loss and eta (`--force` to redo).
- `--groups potential` (not run by default) makes the same constraint on potential density sigma_0 (`--loss negative_grad_density_huber --eps 8.6e-8`), an earlier variant not in the paper.

| Run (`inference/...`) | Equivalent command (`cd Diffusion_Model`) |
|---|---|
| `optimal/none` | `python generate.py --prefix optimal --name none --batch 16 --projection none` |
| `optimal/none_border0` (boundary projection) | `python generate.py --prefix optimal --name none_border0 --batch 16` |
| `optimal/zero_mean_border0` (T,S mean) | `python generate.py --prefix optimal --name zero_mean_border0 --batch 16 --loss zero_mean --eta 0.1 --eps 0.01 --lbd0 1` |
| `optimal/mean_density_border0` (mean density) | `python generate.py --prefix optimal --name mean_density_border0 --batch 16 --loss mean_density --eta 0.01 --eps 0.02 --lbd0 1` |
| `optimal/negative_grad_density_huber_insitu_border0_30` (increasing density, eta = 30) | `python generate.py --prefix optimal --name negative_grad_density_huber_insitu_border0_30 --batch 16 --loss negative_grad_density_huber_insitu --eta 30 --eps 8.2e-8 --lbd0 1` |
| `sweep_negative_grad_density_huber_insitu_border0/negative_grad_density_huber_insitu_border0_<eta>` (group `sweep`) | `python generate.py --prefix sweep_negative_grad_density_huber_insitu_border0 --name negative_grad_density_huber_insitu_border0_<eta> --batch 8 --loss negative_grad_density_huber_insitu --eta <eta> --eps 8.2e-8 --lbd0 1` |

Sweep: eta = 1, 3, 5, 7, 10, 30, 50, 60, 70, 80, 90, 100, 300 (eta = 0 is `optimal/none_border0`).

### 3. Data batch and median members (a posteriori steps 0 and 1)

```bash
cd Results/notebooks/a_posteriori
python 0_data_batch.py                                                         # 16 training states -> inference/optimal/data/<timestamp>/states.npy
python 1_select_median.py                                                      # median member of each run of inference/optimal
python 1_select_median.py --prefix sweep_negative_grad_density_huber_insitu_border0   # median member of each eta of the sweep
```

- Step 0: the 16 training states the a posteriori reference run starts from.
- Step 1: in each batch, the member whose zonal density section has the median RMSE to the mean section of 200 training states, written to `aposteriori/`.

Then continue with [steps 2 to 4](#regenerating-the-a-posteriori-runs-nemo).

## Repository layout

Scripts find each other through paths relative to the repository root: keep this layout.

```
DATA.md, FIGURES.md, NEMO.md      documentation
paper_figures/                    PNG copies of the paper figures
scripts/
  unpack_data.py                  unpacks oceandata_required.zip into $OCEANDATA
  export_normalisation_infos.py   rewrites Diffusion_Model/data/normalisation_infos.npz from the training dataset
Diffusion_Model/
  configs/base_config.py          training configuration
  train/                          train.py, DiffusionModel.py, backbones/ (U-Net), utils.py
  DataLoader.py, TransformFields.py   training dataset loading, normalisation
  data/normalisation_infos.npz    normalisation statistics and land masks (7 kB)
  generate.py                     sampling, unconstrained or constrained (Algorithm 1)
  pipelines/                      State.py (density, observation operators), losses.py (constraints, boundary projection),
                                  sampling.py (constrained sampling loop), pipeline_tensor.py (diffusers pipeline)
  post_processing.py              un-normalisation
  diffusion-env.yml               conda env `diffusion`
Results/
  analysis_scripts/               metrics.py (NEMO TEOS-10 polynomial: sigma_0, in situ density of the constraint), mean density profiles, 1° mesh mask
  a_posteriori/                   convert_state.py (generated state -> 1° -> 1/4° restart)
    dinostics/                    NEMO grid and regridding library; environment_dino.yml (env `dinostics`)
  notebooks/generate/             generate_paper_runs.py (all sampling runs), 4_generate_huber_sweep.py (eta sweep alone)
  notebooks/a_posteriori/         steps 0 to 4, settings.py, selection.py (median criterion), sync_jz.py (Jean-Zay)
  figures/                        one script per figure or table, make_all.py, loading.py, ocean.py, plotting.py
```
