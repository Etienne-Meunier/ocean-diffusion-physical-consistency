# Figures of the paper and how they are computed

Every figure and table of the paper, in paper order, with:

- the figure as printed (PNG copy in `paper_figures/`);
- the command, its output file and the runs it reads;
- what is computed (equations, key lines of code).

Quantities shared by several figures are defined once in [Common quantities](#common-quantities) at the end.

Code: `Results/figures/`, one script per figure, sharing three modules:

- `loading.py`: finds the runs under `$OCEANDATA`, opens the NEMO grids with xnemogcm/xgcm, and turns the normalised model states into physical fields (`to_dataset`).
- `ocean.py`: the oceanographic quantities. It takes fields and a grid and reads no files.
- `plotting.py`: style, run labels, the stretched depth axis, section panels, maps, and `save`, which writes the provenance of the figure (script, git commit, input folders) into the PDF metadata.

- Libraries: numpy, xarray, torch (inverse normalisation), xgcm, xnemogcm, gsw (TEOS-10), scikit-learn (k-means), pandas (LaTeX table), matplotlib, cartopy, cmocean.
- sigma_0 (figures only) and the in situ density of the constraint both use the NEMO polynomial of `Results/analysis_scripts/metrics.py` ([Densities](#potential-density-sigma_0-and-in-situ-density)).

## Running the scripts

Run the scripts in the `diffusion` environment (`Diffusion_Model/diffusion-env.yml`):

```bash
export OCEANDATA=/path/to/oceandata/      # root of the data, see README.md and DATA.md
export PAPER_FIGURES=/path/to/output      # optional, default Results/figures/output
cd Results/figures
python make_all.py                        # every figure and table, in paper order
python make_all.py fig03_constraint_strength tabB1_scores   # only some of them
python fig05_n2_sections.py               # or one script directly
```

- `make_all.py` runs each script in its own process and lists failures at the end.
- Notation: `<INF>` = `$OCEANDATA/models/dino-fusion/tav0h83b/inference`, `<FIG>` = `$PAPER_FIGURES`.
- Scripts read the latest `<timestamp>/` of each run folder.

Environment variables:

- `PAPER_RUN`: model folder, default `tav0h83b`.
- `PAPER_DENSITY_RUN`: the increasing density run of the figures, default `negative_grad_density_huber_insitu_border0_30`, i.e. eta = 30.
- `PAPER_SWEEP`: folder of the eta sweep, default `sweep_negative_grad_density_huber_insitu_border0`.

Inputs:

- All scripts: the 1° grid (`Dino-Fusion-Data/Restart-format/1deg_restart`) and the normalisation statistics (`Diffusion_Model/data/normalisation_infos.npz`, or the training dataset when present).
- Figures 1 to 6, B1, C1, Table B1: the data archive only (DATA.md).
- Figures 7 to 11: also the 1/4° grid (`restart25_arch`), the step 2 restarts and the NEMO outputs of steps 3 and 4. These are not distributed (README.md, "Regenerating the a posteriori runs", and NEMO.md); without them the scripts stop with a message.

Running time: seconds to minutes per script. Longest: Figures 3 and C1 (all sweep states), 10 (V outputs of month 2 and year 2), 11 (one MLD map per weekly output).

The runs and their labels in the figures:

| Run folder (`<INF>/optimal/...`) | Label | Sampling |
|---|---|---|
| `data` (`states.npy`) | Data | 16 training states, the reference of the a posteriori runs (`a_posteriori/0_data_batch.py`) |
| `none` | No constraint | unconstrained, no projection |
| `none_border0` | Boundary projection | unconstrained, land set to zero after each step (eta = 0 of the sweep) |
| `negative_grad_density_huber_insitu_border0_30` | Increasing rho constraint, eta = 30 | increasing (in situ) density constraint |
| `zero_mean_border0` | T,S mean constraint | basin mean T, S constraint |
| `<PAPER_SWEEP>/negative_grad_density_huber_insitu_border0_<eta>` | eta | increasing density constraint, batches of 8, eta = 1 to 300 |

Batches of `optimal` have 16 states: "mean over the states" means over these 16.

---

## Main text

### Figure 1: one generated state against the data (`fig:fields_unconstrained`)

| | |
|---|---|
| ![](paper_figures/fig01_fields_T_5m.png) | ![](paper_figures/fig01_fields_S_136m.png) |
| ![](paper_figures/fig01_fields_clusters_5m.png) | ![](paper_figures/fig01_fields_clusters_136m.png) |

Command: `python fig01_fields.py`.

Output: `<FIG>/fig01_fields_{T_5m,S_136m,clusters_5m,clusters_136m}.pdf`.

Runs: `optimal/data`, `optimal/none`.

Each panel compares the first training state (left map) with the first state generated without constraint (right map). The top panels show the temperature at the level nearest to 5 m and the salinity at the level nearest to 136 m. The bottom panels show the level clusters of (T, S) at these two levels ([Level clusters](#level-clusters-figure-1)).

### Figure 2: stratification without constraint (`fig:density_profile_unconstrained`)

| Left | Right |
|---|---|
| ![](paper_figures/fig02_density_unconstrained_correlation.png) | ![](paper_figures/fig02_density_unconstrained_sections.png) |

Command: `python fig02_density_unconstrained.py`.

Output: `<FIG>/fig02_density_unconstrained_correlation.pdf` (left) and `<FIG>/fig02_density_unconstrained_sections.pdf` (right).

Runs: `optimal/data`, `optimal/none`.

Left: for each level `k`, take the basin mean of sigma_0, i.e. its area-weighted mean over the ocean cells of the level, `m_k(s)` for state `s`. The panel shows the Pearson correlation of `m_k` and `m_l` over the 16 states, for every pair of levels (the deepest level, land everywhere, is dropped):

```python
area = (grid.mask.e1t * grid.mask.e2t).where(grid.mask.tmask == 1)
means = ((sigma0 * area).sum(['y_c', 'x_c']) / area.sum(['y_c', 'x_c'])).values[:, :-1]   # (state, level)
C = np.corrcoef(means.T)                                                                    # (level, level)
```

Right: [zonal section of sigma_0](#zonal-sections), averaged over the 16 states. The inset is the profile averaged over the latitudes of the re-entrant channel (65°S to 45°S, between the dashed lines).

### Figure 3: strength of the constraint (`fig:constraint_strength`)

![](paper_figures/fig03_constraint_strength.png)

Command: `python fig03_constraint_strength.py`. The script prints the plotted values.

Output: `<FIG>/fig03_constraint_strength.pdf`.

Runs: `optimal/data`, `optimal/none_border0` (eta = 0), and the 13 runs of the sweep `<PAPER_SWEEP>/negative_grad_density_huber_insitu_border0_<eta>/` (batches of 8).

The figure plots three curves against the dual step eta of the sampler:

- Blue: the [N^2 error](#n2-error), mean +/- standard deviation over the states.
- Orange: the RMSE between the batch-mean sigma_0 field and the data-mean sigma_0 field, over the 3D ocean cells, each cell counted once.
- Green: the [sliced Wasserstein-1 distance](#sliced-wasserstein-distance-between-t-s-distributions) between the (T, S) distribution of each state and that of the pooled data, mean +/- standard deviation over the states.

The RMSE is:

$$
\mathrm{RMSE} = \sqrt{ \frac{1}{N} \sum_{c\ \mathrm{ocean}} \left( \overline{\sigma_0}^{\mathrm{batch}}(c) - \overline{\sigma_0}^{\mathrm{data}}(c) \right)^2 }
$$

Since the RMSE of a batch mean depends on the batch size, it uses only the first 8 states of the eta = 0 run, which has 16 (the first 8 are those of a batch of 8 with the same seed). The per-state metrics use all 16 states. The dotted lines are the data references:

- the mean N^2 error of the 16 training states;
- the mean RMSE of 200 random 8-state subsets of the training states;
- the mean W_1 of the training states.

The last two are optimistic, because each training state is part of the reference it is compared to. The title, "... wasserstein_ts", is printed as in the paper PDF.

### Figure 4: stratification with the constraints (`fig:density_profile_constraints`)

![](paper_figures/fig04_density_constraints.png)

Command: `python fig04_density_constraints.py`.

Output: `<FIG>/fig04_density_constraints.pdf`.

Runs: `optimal/negative_grad_density_huber_insitu_border0_30`, `optimal/zero_mean_border0`.

The panels are the same as the right part of Figure 2: [zonal section of sigma_0](#zonal-sections), averaged over the 16 states, for the increasing density constraint (eta = 30) and for the T,S mean constraint.

### Figure 5: N^2 sections (`fig:n2_sections`)

![](paper_figures/fig05_n2_sections_a.png)
![](paper_figures/fig05_n2_sections_b.png)

Command: `python fig05_n2_sections.py`. The script prints the fraction of section cells with N^2 < 0.

Output: `<FIG>/fig05_n2_sections_a.pdf` (data, no constraint) and `<FIG>/fig05_n2_sections_b.pdf` (increasing density, T,S mean).

Runs: `optimal/{data, none, negative_grad_density_huber_insitu_border0_30, zero_mean_border0}`.

- [N^2](#n2-error) at every interface between two vertically adjacent ocean cells.
- Zonal mean weighted by the lower cell volume, averaged over the 16 states, placed at the mid-depth of the two T levels.
- Colour: `asinh(N^2 / 1e-7 s^-2)` (linear near zero, logarithmic beyond). Red: N^2 < 0 (statically unstable).
- Inset: profile averaged over the channel latitudes.

```python
n2 = brunt_vaisala(ds, grid)                                    # (state, z - 1, y, x), NaN unless both cells are ocean
w = np.where(np.isfinite(n2), volume[1:][None], 0.)             # volume of the lower cell
section = np.nansum(n2 * w, axis=-1) / w.sum(axis=-1)           # zonal mean, (state, z - 1, y)
```

### Figure 6: ocean state and water masses (`fig:state`)

![](paper_figures/fig06_state.png)

Command: `python fig06_state.py`.

Output: `<FIG>/fig06_state.pdf`.

Runs: `optimal/data`, `optimal/negative_grad_density_huber_insitu_border0_30`, `optimal/zero_mean_border0`.

There is one row per setting, and every column is computed over its 16 states:

1. Sea surface temperature: the temperature of the first level, averaged over the states.
2. [Profile clusters](#profile-clusters-figure-6). Each water column is assigned to one of 5 clusters of full (T, S) profiles, fitted on the columns of the first 8 training states. The map shows the most frequent cluster of each column over the states.
3. The clusters in the (S, T) plane. Dashed: the k-means centres, i.e. the profiles of the data. Solid: the mean profile of the columns assigned to each cluster, the states weighted by their number of columns in the cluster. Grey lines are sigma_0 isopycnals.
4. T-S diagram: the fraction of the ocean volume (e1t e2t e3t_0) in each (T, S) bin of 0.5 °C by 0.05 g/kg, averaged over the states, on a log scale. It is drawn separately for the re-entrant channel (yellow to brown) and for the rest of the basin (greys), each normalised by its own volume. Values outside the bins are counted in the edge bins.

### Figure 7: drift over the first ten days (`fig:drift_spatial`)

![](paper_figures/fig07_drift_spatial.png)

Command: `python fig07_drift_spatial.py`. The script prints the domain means.

Output: `<FIG>/fig07_drift_spatial.pdf`.

Runs: the `daily_2m_minimal` NEMO runs of `optimal/{data, none, negative_grad_density_huber_insitu_border0_30, zero_mean_border0}`. For each run, the script reads the 1/4° restart `aposteriori/restart_1_4deg_minimal.nc` and the daily means `aposteriori/results_daily_2m_minimal/DINO_1d_grid_T_3D.nc`.

- Initial state: median member of each batch (`a_posteriori/1_select_median.py`), regridded to a 1/4° restart at rest (`a_posteriori/2_convert_restart.py`).
- Maps: [column drift](#column-drift) averaged over the first 10 daily outputs (RMS over depth of the temperature change since day 0). Title: area-weighted domain mean.
- Three log colour scales (data, no constraint, the two constraints), each spanning the 2nd to 98th percentile of its maps.

### Figure 8: drift against the N^2 error (`fig:drift_correlation`)

![](paper_figures/fig08_drift_vs_n2_error.png)

Command: `python fig08_drift_vs_n2_error.py`. The script prints the (eta, drift, N^2 error) table.

Output: `<FIG>/fig08_drift_vs_n2_error.pdf`.

Runs: the `daily_2w_minimal` NEMO runs (two weeks) of every run of the sweep with eta <= 30, and of `optimal/none_border0` for eta = 0. For each run, the script reads `aposteriori/selection.json` and the generation it points to, the 1/4° restart and `results_daily_2w_minimal/DINO_1d_grid_T_3D.nc`.

- One point per NEMO run, started from the median member of a batch.
- x: [N^2 error](#n2-error) of that member on the 1° grid (log scale).
- y: domain mean of the [column drift](#column-drift) over the first 10 days, as in Figure 7.
- The member comes from `selection.json` (generation folder, member index):

```python
selection = read_json(f'{folder}/selection.json')        # {'generation_rel': ..., 'member': ..., 'eta': ...}
member = np.load(f'{OCEANDATA}/{selection["generation_rel"]}/generated.npy')[selection['member']][None]
```

### Figure 9: density after two months and two years (`fig:aposteriori_density`)

![](paper_figures/fig09_density_aposteriori_2m.png)
![](paper_figures/fig09_density_aposteriori_2y.png)

Command: `python fig09_density_aposteriori.py`.

Output: `<FIG>/fig09_density_aposteriori_2m.pdf` (top) and `<FIG>/fig09_density_aposteriori_2y.pdf` (bottom).

Runs: the `daily_2m_minimal` (`DINO_1d_grid_T_3D.nc`) and `weekly_2y_minimal` (`DINO_7d_grid_T_3D.nc`) runs of `optimal/{none, negative_grad_density_huber_insitu_border0_30, zero_mean_border0}`.

- Panels: [zonal sigma_0 section](#zonal-sections) of the last output (daily mean ending on day 60; 7-day mean ending on day 714).
- Computed on the 1/4° grid, with the output's time-varying `e3t` in the cell volumes.
- Inset: channel profile, as in Figures 2 and 4.

### Figure 10: overturning circulation (`fig:aposteriori_amoc`)

![](paper_figures/fig10_amoc_2m.png)
![](paper_figures/fig10_amoc_2y.png)

Command: `python fig10_amoc.py`. The script prints the range of psi.

Output: `<FIG>/fig10_amoc_2m.pdf` (top) and `<FIG>/fig10_amoc_2y.pdf` (bottom).

Runs: the `daily_2m_minimal` (`DINO_1d_grid_V_3D.nc`) and `weekly_2y_minimal` (`DINO_7d_grid_V_3D.nc`) runs of `optimal/{data, none, negative_grad_density_huber_insitu_border0_30, zero_mean_border0}`.

- Panels: [depth-space overturning stream function](#overturning-stream-function).
- Top: mean of the last 30 daily means of the two-month runs.
- Bottom: mean of the weekly means within the last 360 days of the two-year runs ("year 2").
- South of 45°S (re-entrant channel) left out.
- Symmetric colour scale: half range = 99th percentile of |psi| over the panels, rounded up to 4 Sv; contours every 4 Sv.

### Figure 11: mixed layer depth poleward of 45° (`fig:aposteriori_mld_hl`)

![](paper_figures/fig11_mld_lat45.png)

Command: `python fig11_mld.py` (`--all-latitudes` also writes `<FIG>/fig11_mld_all.pdf`, the same over all latitudes, not in the paper).

Output: `<FIG>/fig11_mld_lat45.pdf`.

Runs: the `weekly_2y_minimal` runs of `optimal/{data, none, zero_mean_border0, negative_grad_density_huber_insitu_border0_30}`. The script reads the 1/4° restart (time 0) and `DINO_7d_grid_T_3D.nc`.

- [Mixed layer depth](#mixed-layer-depth) of every column, from the initial restart then from each 7-day mean of T and S: the MLD of a weekly mean state, not the weekly mean of the MLD.
- Columns with |latitude| >= 45° of each hemisphere.
- Each gives the area mean (e1t e2t weights) and the deepest MLD.
- Time: years of the 360-day calendar, at the centre of each weekly mean.

---

## Appendix

### Table A1: sampling parameters (`tab:sampling`)

This table is written by hand in the paper. Its values are the arguments of `Results/notebooks/generate/generate_paper_runs.py` (see README.md) and are stored in the `args.json` of each run.

### Figure B1: the Deep Water and Bottom Water boxes (`fig:boxes`)

![](paper_figures/figB1_boxes_paper.png)

Command: `python figB1_boxes.py`.

Output: `<FIG>/figB1_boxes.pdf`.

Runs: none, only the 1° grid.

The paper shows a hand-drawn schematic (above). The script draws the boxes from the same definition as the box metrics of Table B1 (`ocean.box_masks`), on a meridional section of the 1° grid at the column x = 30. Grey is land, and the dashed lines mark 30°S, 30°N, 500 m and 1500 m.

```python
lat, depth = np.abs(grid.mask.gphit), grid.mask.gdept_0
boxes = {'BW': ~((depth < 1500) & (lat < 30)),                       # U-shaped: deep, or poleward of 30°
         'DW': (depth > 500) & (depth < 1500) & (lat < 30)}
```

### Table B1: box metrics, density and N^2 errors (`tab:scores`)

Command: `python tabB1_scores.py`. The script prints the table.

Output: `<FIG>/tabB1_scores.tex`, the body of `figures/a_priori/stratification/score_table.tex` of the paper, preceded by its provenance as `%` comments.

Runs: `optimal/{data, none, none_border0, negative_grad_density_huber_insitu_border0_30, zero_mean_border0}`.

The rows are Data, No constraint, Boundary projection, Increasing rho constraint (eta = 30) and T,S mean constraint. The columns are:

- the [box means](#box-metrics) of T and S over the Bottom Water and Deep Water boxes, given for the generated settings as their bias to the data mean;
- the [N^2 error](#n2-error).

Each cell is the mean +/- standard deviation (ddof = 1) over the 16 states, rounded to one decimal. The output body is identical to the table of the paper.

### Figure C1: T-S histograms of the sweep (`fig:ts_histograms`)

![](paper_figures/figC1_ts_histograms.png)

Command: `python figC1_ts_histograms.py`.

Output: `<FIG>/figC1_ts_histograms.pdf`.

Runs: `optimal/data`, `optimal/none_border0` (eta = 0), and the runs of the sweep.

- Panels: data and eta = 0, 10, 30, 100, 300.
- Each: fraction of ocean cells per (T, S) bin, states of the run pooled, each cell counted once (as in the [sliced W_1](#sliced-wasserstein-distance-between-t-s-distributions)).
- 120 x 120 bins spanning the 0.1 to 99.9 percentiles of all (T, S) of the data and the sweep.
- Red contours: smallest regions of the data histogram holding 50 % (solid), 90 % (dashed), 99 % (dotted) of its cells.
- Grey: sigma_0 isopycnals. Title: W_1 of the run.

The contour levels are the histogram values above which the bins hold each fraction of the mass:

```python
values = np.sort(h.ravel())[::-1]
cumulative = np.cumsum(values) / values.sum()
levels = sorted({values[np.searchsorted(cumulative, f)] for f in (0.5, 0.9, 0.99)})
```

### Section E: mixed layer depth (`app:mld`)

This section defines the MLD of Figure 11 and has no figure of its own. See [Mixed layer depth](#mixed-layer-depth).

---

## Common quantities

### Physical fields

- Model states `x`: normalised, shape (state, 37, 208, 64): T and S on 18 levels (one out of two) and SSH, zero-padded to 208 x 64.
- `loading.to_dataset` inverts the normalisation (`pipelines.State.Observer.unnormalized`, same code as the sampler), removes the padding and interpolates back to 36 levels.
- Output: conservative temperature `toce` [°C], absolute salinity `soce` [g kg-1], on (state, z_c, y_c, x_c), T points of the 1° grid, NaN on land.
- Grids: `xnemogcm.open_domain_cfg` (`domain_cfg_out.nc`, `mesh_mask.nc`), float64 cast to float32; xgcm metrics from `xn.get_metrics`.
- Notation: `V_{i,j,k} = e1t e2t e3t_0`, volume of T cell (i, j, k), k increasing downward, V = 0 on land (`ocean.cell_volume`).

### Potential density sigma_0 and in situ density

**sigma_0** (all the figures, the median selection; not the constraint):

$$
\sigma_0 = \rho(S, T, p = 0) - 1000
$$

`ocean.sigma0` calls `get_density_at_surface` of `Results/analysis_scripts/metrics.py`. This is the zn0 term of the polynomial TEOS-10 equation of state of NEMO, the 75-term fit of Roquet et al. (2015), evaluated at the surface. With `zt = T / 40` and `zs = sqrt(|S + 32| * 0.875 / 35.16504)`:

$$
\rho(S, T, 0) = \sum_{a, b} \mathrm{EOS}_{ab0}\; zs^{a}\; zt^{b}
$$

- Computed in float64: rho is about 1027 kg m-3, and float32 resolution (about 1e-4) would turn the small differences of homogeneous columns into ties.
- Cross-check against full TEOS-10 (`gsw.sigma0`): on the 6.66 million ocean cells of the 16 training states, max error 2.0e-4 kg m-3, mean 9e-5. On the unconstrained states (wider T, S range), max 2.7e-4.

**In situ density step** (the increasing density constraint, paper eq. delta_local; `Observer.density_step_local` in `pipelines/State.py`, loss `NegativeGradDensityHuberInSitu` in `pipelines/losses.py`):

$$
\delta_{i,j,k} = \rho(T_{k+1}, S_{k+1}, z_{k+1/2}) - \rho(T_k, S_k, z_{k+1/2})
$$

- Both parcels are taken to the depth of their interface, `z_{k+1/2}` = `gdepw_0[k+1]` of the 1° mesh mask.
- `rho(T, S, z)` is the same NEMO polynomial with its pressure terms (`get_density_at_depth_tensor` of `metrics.py`, `zh = z * 1e-4`). The pressure-only term r0(z) is left out: it cancels in the difference.
- The figures do not use this step: their stability metric is the [N^2 error](#n2-error) (full TEOS-10).

### Zonal sections

The volume-weighted zonal mean of sigma_0 over the ocean cells of each row and level (`ocean.zonal_mean`, `ocean.zonal_sections`) is:

$$
\overline{\sigma_0}^{x}(j, k) = \frac{\sum_i V_{i,j,k}\, \sigma_{0, i,j,k}}{\sum_i V_{i,j,k}}
$$

- 1° grid: the deepest level (all land) is dropped.
- Depth axis stretched as `depth ** 0.625` (wider upper ocean).
- Insets: section mean over latitudes [-65, -45[, the re-entrant channel (`ocean.channel_profile`).
- A posteriori sections use the e3t of each NEMO output in V.

### N^2 error

The squared buoyancy frequency at the interface between the cells k and k + 1 (paper eq. n2, `ocean.brunt_vaisala`) is computed with the full TEOS-10 of gsw, at the pressure of the T-point depths gdept_0:

$$
N^2_{i,j,k+1/2} = \frac{g^2 \rho^\ast}{p_{k+1} - p_{k}} \left[ \beta^\ast (S_{k+1} - S_k) - \alpha^\ast (T_{k+1} - T_k) \right]
$$

```python
n2, _ = gsw.Nsquared(SA=s, CT=t, p=gsw.p_from_z(-gdept_0, gphit), lat=gphit, axis=1)
n2 = np.where(tmask[:-1] & tmask[1:], n2, np.nan)
```

- Unlike sigma_0, N^2 compares the two cells at their interface pressure, so it includes the pressure dependence of thermal expansion (matters at depth).
- N^2 error (paper eq. n2_error, `ocean.n2_error`): the percentage of the ocean volume lying right under an unstable interface, each pair of adjacent ocean cells counted with the volume of the lower cell:

$$
E_{N^2} = 100 \times \frac{\sum_{i,j,k} V_{i,j,k+1}\, \mathbf{1}\{N^2_{i,j,k+1/2} < 0\}}{\sum_{i,j,k} V_{i,j,k+1}}
$$

### Box metrics

The box metrics are the volume-weighted means of T and S over the boxes of `ocean.box_masks` (Figure B1), using the cell depth gdept_0 and latitude gphit (`ocean.box_means`):

$$
\overline{T}^{B} = \frac{\sum_{c \in B} V_c T_c}{\sum_{c \in B} V_c}, \qquad B \in \{\mathrm{DW}, \mathrm{BW}\}
$$

The boxes are defined as:

- DW: 500 m < depth < 1500 m and |lat| < 30°;
- BW: depth >= 1500 m or |lat| >= 30°.

```python
ds[f].weighted(volume.where(box, 0.)).mean(('z_c', 'y_c', 'x_c'))
```

### Sliced Wasserstein distance between T-S distributions

Paper eq. sliced_w1, `ocean.sliced_wasserstein`:

- Compares the (T, S) distribution of the ocean cells of one state (each cell once) with that of the 16 training states pooled.
- T and S divided by their standard deviation over the pooled data.
- Projection on N_theta = 64 directions `u_m = (cos theta_m, sin theta_m)`, `theta_m = (m - 1) pi / 64`.
- 1D distance per direction: mean absolute difference of quantile functions at N_q = 1000 probabilities `p_i = (i - 1/2) / 1000`.

$$
W_1(\mu, \nu) = \frac{1}{N_\theta} \sum_{m=1}^{N_\theta} \frac{1}{N_q} \sum_{i=1}^{N_q} \left| F^{-1}_{\mu, m}(p_i) - F^{-1}_{\nu, m}(p_i) \right|
$$

```python
directions = np.stack([np.cos(angles), np.sin(angles)]) / pooled.std(0)[:, None]    # (2, 64)
reference = quantiles((pooled @ directions).T)                                      # (64, 1000)
w1 = np.abs(quantiles((state @ directions).T) - reference).mean()
```

### Level clusters (Figure 1)

`ocean.LevelClusters` fits one k-means per level, with 5 clusters, 10 initialisations and seed 0, on the (T, S) of the ocean cells of the level (paper Appendix tech:clustering). The fit uses the first N_FIT = 16 training states, after two steps:

1. The basin mean of the level (area-weighted, `xgcm.Grid.average`) is removed from each state.
2. T and S are divided by their standard deviation over the cells of the level.

The cells of any other state are assigned to the nearest centre after removing their own basin mean. The clusters are numbered by increasing sigma_0 of their centre, after adding back the mean of the level over the fitted states.

### Profile clusters (Figure 6)

`ocean.ProfileClusters` (paper Appendix tech:clustering-profiles):

- k-means (5 clusters, 10 initialisations, seed 0) on the full (T, S) profile of each column (72 values).
- Below the bottom, a column is filled with its deepest ocean value (shallow columns compared on their own water).
- T and S divided by their standard deviation over the fitted columns.
- Clusters numbered by increasing surface sigma_0 of their centre.

### Column drift

The column drift (`ocean.column_drift`) is the RMS over depth of the change of temperature since the initial restart, weighted by the layer thickness e3t of each output. It is then averaged over the first n = 10 daily outputs:

$$
d_{i,j} = \frac{1}{n} \sum_{t=1}^{n} \sqrt{ \frac{\sum_k e_{3t}(t)\, (T_{i,j,k}(t) - T_{i,j,k}(0))^2}{\sum_k e_{3t}(t)} }
$$

```python
e3t = T.e3t.where(grid.mask.tmask == 1.0, 0.)
drift = np.sqrt(((T.toce - initial) ** 2).weighted(e3t).mean('z_c')).mean('t')
domain_mean = grid.xgrid.average(drift, ['X', 'Y'])                  # area-weighted, ocean columns
```

### Overturning stream function

The depth-space meridional overturning stream function (`ocean.overturning`) is computed from the XIOS time means of the thickness-weighted velocity `voce_e3v` = v e3v:

$$
\psi(y, z_k) = \frac{1}{10^6} \sum_{k' \le k} \sum_i \langle v\, e_{3v} \rangle_{i,j,k'}\; e_{1v, i,j}
$$

It is the northward transport above the bottom of level k, cumulated from the surface, in Sv. It is NaN on the levels without a wet V point along the row, and plotted on the nominal level depths gdept_1d.

```python
psi = (V.voce_e3v * grid.domain.e1v).mean('t').sum('x_c').cumsum('z_c') / 1e6
psi = psi.where(grid.mask.vmask.any('x_c'))
```

### Mixed layer depth

The mixed layer depth follows the density threshold criterion of de Boyer Montégut et al. (2004), with z_r = 10 m and Delta sigma = 0.03 kg m-3 (paper eqs. mld_target, mld; `ocean.mixed_layer_depth`). The reference density is interpolated at z_r, `k_r` being the first level with `z_{k_r} >= z_r`:

$$
\sigma^\ast = (1 - w)\, \sigma_{k_r - 1} + w\, \sigma_{k_r} + \Delta\sigma, \qquad w = \frac{z_r - z_{k_r-1}}{z_{k_r} - z_{k_r-1}}
$$

Let `k_m` be the first ocean level at or below k_r with `sigma_{k_m} > sigma*`. The MLD is interpolated between the levels k_m - 1 and k_m:

$$
\mathrm{MLD} = z_{k_m-1} + f\,(z_{k_m} - z_{k_m-1}), \qquad f = \min\left(1, \max\left(0, \frac{\sigma^\ast - \sigma_{k_m-1}}{\sigma_{k_m} - \sigma_{k_m-1}}\right)\right)
$$

- If sigma* is never exceeded, the column is mixed to the bottom: MLD = depth of its deepest ocean level.
- z_k is the nominal T-level depth gdept_1d.
- Depths, areas and latitudes read from `mesh_mask.nc` in float64, not the float32 copies of `loading.Grid`, as for the paper series.
- Hemisphere statistics (`ocean.hemisphere_mld`): area mean (e1t e2t weights) and maximum over the ocean columns of each hemisphere with |latitude| >= 45° (all latitudes with `--all-latitudes`, not in the paper).
