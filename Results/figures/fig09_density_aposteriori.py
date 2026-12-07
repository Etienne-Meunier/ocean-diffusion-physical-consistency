"""Figure 9 (fig:aposteriori_density): zonal sigma_0 section after two months (top) and two years (bottom) of
integration by the 1/4° NEMO model, started from the selected member generated without constraint (a), with the
increasing density constraint (b) and with the T,S mean constraint (c).

Each section is the volume-weighted zonal mean of sigma_0 of the last output of the run (`ocean.zonal_sigma0_section`,
with the time-varying e3t of the output): the last daily mean (day 59 to 60) of the two-month run (experiment
daily_2m_minimal), the last 7-day mean (day 707 to 714) of the two-year run (experiment weekly_2y_minimal); inset: its
profile averaged between 65°S and 45°S.

Reads: aposteriori/results_<experiment>/DINO_*_grid_T_3D.nc of optimal/{none, <PAPER_DENSITY_RUN>, zero_mean_border0}.
Writes: fig09_density_aposteriori_2m.pdf, fig09_density_aposteriori_2y.pdf.
"""
import loading
import ocean
from plotting import DENSITY_SHORT, NAMES, save, section_row

RUNS = [loading.NONE, loading.DENSITY, loading.TS_MEAN]
EXPERIMENTS = {'2m': loading.EXPERIMENT_2M, '2y': loading.EXPERIMENT_2Y}
DEPTH_MAX, DEPTH_TICKS = 3500, (0, 100, 250, 500, 1000, 2000, 3000)


def last_section(folder, experiment):
    """Day at the end of the last output, and zonal sigma_0 section (z, y) of that output, of the `experiment` run in
    the aposteriori folder `folder`."""
    grid = loading.grid_1_4deg()
    outputs = loading.open_outputs(folder, experiment, 'T_3D')
    T = outputs.isel(t=-1)
    day = (T.t_bounds.values[1] - outputs.t_bounds.values[0, 0]).total_seconds() / 86400
    return day, ocean.zonal_sigma0_section(T, grid).transpose('z_c', 'y_c').values


def compute(experiment):
    """Last sections of the collected `experiment` runs of RUNS: {'folders', 'sections': {run: (z, y)}}."""
    folders = loading.collected_runs(RUNS, experiment, outputs=('T_3D',))
    sections = {}
    for name, folder in folders.items():
        day, sections[name] = last_section(folder, experiment)
        print(f'{name}: {folder}, section of the output ending on day {day:g}')
    return {'folders': folders, 'sections': sections}


def main():
    """Compute, plot and save both rows."""
    grid = loading.grid_1_4deg()
    titles = {loading.NONE: NAMES[loading.NONE], loading.DENSITY: DENSITY_SHORT, loading.TS_MEAN: NAMES[loading.TS_MEAN]}
    for period, experiment in EXPERIMENTS.items():
        computed = compute(experiment)
        sections = computed['sections']
        fig = section_row(list(sections.values()), [titles[m] for m in sections], grid.latitude(), grid.depth(),
                          depth_max=DEPTH_MAX, ticks=DEPTH_TICKS, lines=0.4, profile_width=1.5)
        save(fig, f'fig09_density_aposteriori_{period}.pdf', list(computed['folders'].values()))


if __name__ == '__main__':
    main()
