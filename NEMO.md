# Running the a posteriori NEMO runs

The a posteriori runs integrate the 1/4° DINO configuration of NEMO from the median generated member of each run, regridded to 1/4° by steps 1 and 2 of `Results/notebooks/a_posteriori/` (README.md).

| Experiment | Length | Figures |
|---|---|---|
| `daily_2m_minimal` | 2 months | 7, 9, 10 |
| `weekly_2y_minimal` | 2 years | 9, 10, 11 |
| `daily_2w_minimal` | 2 weeks | 8 |

This file covers:

- what the runs need;
- how to set one up (`3_launch_nemo.py --prepare-only`) and collect it (`4_collect_run.py --external`).

## Requirements

- **NEMO 4.2, DINO configuration.** DINO is the analytical `BASIN` user-defined configuration (`ln_read_cfg = .false.`, `usrdef_*` routines for domain, initial state and the seasonal forcing of `usrdef_sbc.F90`).
  - Version inferred from the namelists, which use NEMO 4.2 names (`rn_Dt`, `ln_1st_euler`).
  - The `ocean.output` header of the paper runs prints `NEMO version 4.0 (2020)`: the exact revision is not recorded.
- **XIOS 2** (server mode on Jean-Zay: 1 `xios_server.exe` per 40 ranks), MPI, NetCDF-4/HDF5 with parallel I/O.
- **`rebuild_nemo`** (optional): merges the per-process final restart. Not needed for the figures.
- **Run template**: folder `restart0/` of the `diffusion` branch of https://github.com/Etienne-Meunier/Dinonline. It holds namelist_cfg, namelist_ref, XIOS xml files (including `file_def_nemo-oce_daily.xml`), the 1/4° domain_cfg_out.nc and mesh_mask.nc, `jobs/launch.sh` and `jobs/mpmd.conf` (Jean-Zay), `scripts/setup_links.sh`.
- **Forcing climatology** `emp_climatology_1_4deg.nc` (evaporation minus precipitation), sha256 `7d0a480683afb209883250c6e7a88e3efa47d73b09ede0a04cc7321bd4122561`. Two identical sources:
  - Zenodo [10.5281/zenodo.17397805](https://doi.org/10.5281/zenodo.17397805): https://zenodo.org/records/17397805/files/emp_climatology_1_4deg.nc?download=1
  - Dinonline release: https://github.com/Etienne-Meunier/Dinonline/releases/download/climatology-v1/emp_climatology_1_4deg.nc
  - Link it with `3_launch_nemo.py --prepare-only --climatology <file>`. On Jean-Zay, `scripts/setup_links.sh` downloads it into `$DINO_CACHE` instead.

## Run parameters

Namelist entries changed from the template (`&namrun`):

| Key | Value | Why |
|---|---|---|
| `cn_ocerst_in` | `'restart_1_4deg.nc'` | link to `aposteriori/restart_1_4deg_minimal.nc`, read from `cn_ocerst_indir = "."` |
| `nn_it000` | `10800001` | `time_counter + 1` of the restart (`conversion_minimal.json`), calendar of the 1/4° spin-up |
| `nn_itend` | `10807200` (2 months), `10886400` (2 years), `10801680` (2 weeks) | `nn_it000 + nsteps - 1`: 7200, 86400 or 1680 steps of `rn_Dt = 720 s` (120 steps per day) |
| `ln_1st_euler` | `.true.` | the restart holds only `tn, sn, sshn` (zero `un, vn`) and the calendar: the first step must be forward Euler |

- `ln_rstart = .true.` and `nn_rstctl = 2` are already set in the template.
- Forcing starts on day 0 (1 January): its phase depends on the time step only, `(kt / 120) mod 360` days.

XIOS outputs (single files, `type="one_file"`):

| Experiment | xml | Files used by the figures |
|---|---|---|
| daily | `file_def_nemo-oce_daily.xml` (copied onto `file_def_nemo-oce.xml`) | `DINO_1d_grid_T_3D.nc` (`toce`, `soce`, `e3t`: Figures 7, 8, 9), `DINO_1d_grid_V_3D.nc` (`voce`, `voce_e3v`: Figure 10) |
| `weekly_2y_minimal` | `file_def_nemo-oce_weekly.xml` | `DINO_7d_grid_T_3D.nc` (Figures 9, 11), `DINO_7d_grid_V_3D.nc` (Figure 10) |

Also written, not used: `*_grid_U_3D.nc` and `DINO_1d_grid_T_2D.nc` (SSH, SST, SSS, fluxes, MLD), and one final restart `DINO_<nn_itend>_restart_<rank>.nc` per process.

Cost: a two-month run writes about 12 GB and took 3.5 min on Jean-Zay (585 NEMO ranks, 13 x 45 decomposition, + 15 XIOS servers).

## Procedure

From `Results/notebooks/a_posteriori/`, after step 2 (`aposteriori/restart_1_4deg_minimal.nc` and `conversion_minimal.json` exist).

**1. Build the run directories** `<aposteriori>/nemo_run_<experiment>/restart0` (dry run without `--execute`):

```bash
python 3_launch_nemo.py --prefix optimal --constraints data none negative_grad_density_huber_insitu_border0_30 zero_mean_border0 \
    --experiment daily_2m_minimal --prepare-only --climatology /path/to/emp_climatology_1_4deg.nc --execute
```

Options:

- `--repo <URL or local clone of Dinonline> --branch diffusion`: template source (default: GitHub).
- `--template <restart0/ folder>`: copy this folder instead of cloning (e.g. one holding your own `nemo` build).
- `--copy-restart`: copy the restart instead of linking it (to move the folder to another machine).

It clones the template, sets the XIOS outputs, links the restart, writes the namelist entries and the launch record `aposteriori/launch_<experiment>.json` (read by step 4), and lists missing inputs (forcing link, `./nemo`). Nothing is submitted.

**2. Run NEMO** in each run directory:

- Put your NEMO build as `./nemo` if the shipped one does not run.
- XIOS in server mode: `mpirun -np <N> ./nemo : -np <M> xios_server.exe`. Attached mode: `mpirun -np <N> ./nemo` with `using_server = false` in `iodef.xml`.
- Done when `time.step` holds `nn_itend` and `ocean.output` ends with `AAAAAAAA`, without any `E R R O R`.

**3. Leave the outputs** in the run directory: the XIOS files listed in the launch record, `ocean.output`, `time.step`. Optionally merge the final restart with `rebuild_nemo` into `DINO_<nn_itend>_restart.nc`.

**4. Collect** (dry run without `--run`):

```bash
python 4_collect_run.py --prefix optimal --experiment daily_2m_minimal --external --run
```

It checks `time.step` and `ocean.output`, moves the outputs (and merged restart) to `aposteriori/results_<experiment>/` with a copy of `ocean.output`, and writes `collect.json`. The figures use a run once its `collect.json` and outputs exist.

**Running on another machine** (where `$OCEANDATA` is not mounted): prepare with `--copy-restart`, copy each `nemo_run_<experiment>/` there, run, copy it back to the same place, then collect.


## Rerunning from the data archive

- The archive (DATA.md) stops at the end of step 1: median members only, no restarts, launch records, `collect.json` or NEMO outputs. Steps 2 to 4 run on them as on new runs (README.md).
- Skip rules: step 2 skips a run with a launch record, step 3 a run with a launch record, step 4 a run with a `collect.json`.
- To redo a run, first remove its `aposteriori/launch_<experiment>.json` and `aposteriori/results_<experiment>/`.
