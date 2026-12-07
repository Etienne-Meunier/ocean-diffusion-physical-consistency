"""Figure 3 (fig:constraint_strength): strength of the increasing density constraint as a function of the dual step
eta of the sampler.

For each eta of the sweep (batches of 8 states) and for eta = 0, the boundary projection alone (`optimal/none_border0`,
a batch of 16 whose first 8 members are those of a batch of 8 of the same seed), on three y axes:
- N^2 error (`ocean.n2_error`), mean +/- standard deviation over the states (all 16 states for eta = 0);
- RMSE between the batch-mean sigma_0 field of the generated states and that of the data, over the 3D ocean cells
  (each cell counted once; first 8 states for eta = 0, the batch size of the sweep);
- sliced Wasserstein-1 distance W_1 between the (T, S) distribution of the ocean cells of each state and the pooled
  distribution of all the data states, T and S in data standard deviations (`ocean.sliced_wasserstein`), mean +/-
  standard deviation over the states.
Dotted: the data, i.e. the 16 training states of the data run: their mean N^2 error, the mean RMSE of N_SUBSETS random
8-state subsets of them, and their mean W_1 (both optimistic, each state being part of the reference).

Reads: optimal/data, optimal/none_border0, the eta sweep <PAPER_SWEEP>/<constraint>_<eta>.
Writes: fig03_constraint_strength.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

import loading
import ocean
from plotting import NAMES, save

N_SUBSETS = 200
TICKS = [0, 10, 30, 100, 300]
COLOR_ERROR, COLOR_RMSE, COLOR_W1 = 'C0', 'C1', 'C2'


def ocean_sigma0(ds, grid):
    """sigma_0 (float32) of the ocean cells of every member of `ds`: (member, n_ocean)."""
    return ocean.sigma0_field(ds, grid).values[:, grid.tmask()].astype(np.float32)


def compute():
    """N^2 errors, RMSE and W_1 of every eta (0: the boundary projection alone), and the data references, printed:
    {'n2_errors': {eta: (member,)}, 'rmses': {eta: float}, 'w1': {eta: (member,)}, 'n2_error_data', 'rmse_data',
    'w1_data'}."""
    grid = loading.grid_1deg()
    runs = {0.: loading.load_run(loading.BORDER)} | {eta: loading.load_states(folder)
                                                     for eta, folder in loading.sweep_dirs().items()}
    n_batch = len(runs[max(runs)])
    data = loading.to_dataset(loading.load_run(loading.DATA))
    datasets = {eta: loading.to_dataset(x) for eta, x in runs.items()}

    sigma_data = ocean_sigma0(data, grid)
    rmse_to_data = lambda s: np.sqrt(np.mean((s.mean(0) - sigma_data.mean(0)) ** 2))
    rng = np.random.default_rng(0)
    subsets = [rng.choice(len(sigma_data), n_batch, replace=False) for _ in range(N_SUBSETS)]
    rmse_data = np.mean([rmse_to_data(sigma_data[i]) for i in subsets])
    rmses = {eta: rmse_to_data(ocean_sigma0(ds, grid)[:n_batch]) for eta, ds in datasets.items()}

    ts_data = ocean.ocean_ts(data, grid)
    w1 = ocean.sliced_wasserstein(ts_data)
    w1s = {eta: w1(ocean.ocean_ts(ds, grid)) for eta, ds in datasets.items()}
    n2_errors = {eta: ocean.n2_error(ds, grid) for eta, ds in datasets.items()}
    out = {'n2_errors': n2_errors, 'rmses': rmses, 'w1': w1s, 'n2_error_data': ocean.n2_error(data, grid).mean(),
           'rmse_data': rmse_data, 'w1_data': w1(ts_data).mean()}
    for eta in runs:
        print(f'eta {eta:g}: N^2 error {n2_errors[eta].mean():.2f} +/- {n2_errors[eta].std(ddof=1):.2f} %, '
              f'RMSE {rmses[eta]:.3f} kg m-3, W1 {w1s[eta].mean():.4f}')
    print(f'data: N^2 error {out["n2_error_data"]:.3f} %, RMSE of b{n_batch} subsets {rmse_data:.3f} kg m-3, '
          f'W1 {out["w1_data"]:.4f}')
    return out


def plot(computed):
    """The three curves against eta on a symlog axis, each with its own y axis (the third with an offset spine)."""
    fig, ax = plt.subplots(figsize=(9, 2.1))
    etas = np.asarray(list(computed['n2_errors']))
    ticks = etas[np.isin(etas, TICKS)]

    def band(axis, values, color, marker):
        """Mean of each array of `values` against eta, with a +/- std band."""
        mean = np.asarray([v.mean() for v in values])
        std = np.asarray([v.std(ddof=1) for v in values])
        axis.fill_between(etas, mean - std, mean + std, color=color, alpha=0.25, linewidth=0)
        axis.plot(etas, mean, marker, color=color, markersize=3)

    band(ax, computed['n2_errors'].values(), COLOR_ERROR, 'o-')
    ax.axhline(computed['n2_error_data'], color=COLOR_ERROR, linestyle=':', linewidth=1)
    ax.set_ylabel('$N^2$ error [%]', color=COLOR_ERROR)
    ax.tick_params(axis='y', colors=COLOR_ERROR)
    ax.set_ylim(bottom=0)

    ax_rmse = ax.twinx()
    ax_rmse.plot(etas, list(computed['rmses'].values()), 's-', color=COLOR_RMSE, markersize=3)
    ax_rmse.axhline(computed['rmse_data'], color=COLOR_RMSE, linestyle=':', linewidth=1)
    ax_rmse.set_ylabel(r'RMSE to data $\sigma_0$ [kg m$^{-3}$]', color=COLOR_RMSE)
    ax_rmse.tick_params(axis='y', colors=COLOR_RMSE)
    ax_rmse.set_ylim(bottom=0)

    ax_w1 = ax.twinx()
    ax_w1.spines['right'].set_position(('axes', 1.1))
    band(ax_w1, computed['w1'].values(), COLOR_W1, '^-')
    ax_w1.axhline(computed['w1_data'], color=COLOR_W1, linestyle=':', linewidth=1)
    ax_w1.set_ylabel(r'sliced $W_1$ to data $(T, S)$ [data std]', color=COLOR_W1)
    ax_w1.tick_params(axis='y', colors=COLOR_W1)

    ax.set_xscale('symlog', linthresh=10, linscale=0.5)
    ax.set_xlim(-1.5, 1.2 * etas.max())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{e:g}' for e in ticks])
    ax.minorticks_off()
    ax.set_xlabel(r'$\eta$')
    ax.legend(handles=[plt.Line2D([], [], color='gray', linestyle=':', linewidth=1, label=NAMES[loading.DATA])],
              loc='upper center', frameon=False)
    ax.set_title('$N^2$ error and distance to the data, wasserstein_ts', loc='left')
    return fig


def main():
    """Compute, plot and save the figure."""
    sources = [loading.data_dir(), loading.run_dir(loading.BORDER), *loading.sweep_dirs().values()]
    save(plot(compute()), 'fig03_constraint_strength.pdf', sources)


if __name__ == '__main__':
    main()
