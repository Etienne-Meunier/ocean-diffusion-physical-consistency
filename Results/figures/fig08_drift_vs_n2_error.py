"""Figure 8 (fig:drift_correlation): domain mean of the temperature drift over the first ten days of integration
(as Figure 7) against the N^2 error of the initial state, for the runs of the eta sweep of the increasing density
constraint with eta <= ETA_MAX, eta = 0 being the boundary projection alone.

Each run is a two-week 1/4° NEMO run (experiment daily_2w_minimal) started from the selected member of its batch of
8 (`selection.json`); the N^2 error (`ocean.n2_error`) is that of this member on the 1° grid. The drift is the
area-weighted domain mean of `ocean.column_drift` over the first FIRST_DAYS daily outputs.

Reads: aposteriori/{selection.json, restart_1_4deg_minimal.nc, results_daily_2w_minimal/DINO_1d_grid_T_3D.nc} of the
runs <PAPER_SWEEP>/<constraint>_<eta> and of optimal/none_border0, and the generation each selection.json points to.
Writes: fig08_drift_vs_n2_error.pdf.
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

import loading
import ocean
from fig07_drift_spatial import FIRST_DAYS, drift
from plotting import save

EXPERIMENT = loading.EXPERIMENT_2W
ETA_MAX = 30


def compute():
    """Drift and N^2 error of the selected member of every collected run with eta <= ETA_MAX, sorted by eta, printed:
    list of {'folder', 'eta', 'drift' [°C], 'n2_error' [%]}."""
    folders = (loading.collected_runs(None, EXPERIMENT, prefix=loading.SWEEP, outputs=('T_3D',))
               | loading.collected_runs([loading.BORDER], EXPERIMENT, outputs=('T_3D',)))
    grid = loading.grid_1deg()
    runs = []
    for name, folder in folders.items():
        eta = loading.selection(folder).get('eta', 0.)
        if eta > ETA_MAX:
            continue
        member = loading.to_dataset(loading.selected_member(folder))
        runs.append(dict(folder=folder, eta=eta, drift=drift(folder, EXPERIMENT)[1],
                         n2_error=float(ocean.n2_error(member, grid)[0])))
    runs = sorted(runs, key=lambda run: run['eta'])
    print('eta, domain mean drift (°C), N^2 error (%)')
    for run in runs:
        print(f'{run["eta"]:g}, {run["drift"]:.4f}, {run["n2_error"]:.3f}')
    return runs


def plot(runs):
    """Drift against N^2 error (log axis), the points labelled with eta."""
    fig, ax = plt.subplots(figsize=(4.5, 3.5), layout='constrained')
    errors = [run['n2_error'] for run in runs]
    ax.scatter(errors, [run['drift'] for run in runs], s=18, color='C0')
    for run in runs:
        ax.annotate(rf'$\eta = {run["eta"]:g}$' if run['eta'] == 0 else f'{run["eta"]:g}', (run['n2_error'], run['drift']),
                    xytext=(4, 4), textcoords='offset points', fontsize=7)
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    lo, hi = min(errors) / 1.1, max(errors) * 1.15
    ax.set_xlim(lo, hi)
    ax.set_xticks([t for t in (1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) if lo <= t <= hi])
    ax.set_xlabel('$N^2$ error $E_{N^2}$ of the initial state (%)')
    ax.set_ylabel(f'Domain mean of the RMSE over depth of $T$ to day 0,\nmean of days 1 to {FIRST_DAYS} (°C)')
    ax.grid(alpha=0.3)
    return fig


def main():
    """Compute, plot and save the figure."""
    runs = compute()
    save(plot(runs), 'fig08_drift_vs_n2_error.pdf', [run['folder'] for run in runs])


if __name__ == '__main__':
    main()
