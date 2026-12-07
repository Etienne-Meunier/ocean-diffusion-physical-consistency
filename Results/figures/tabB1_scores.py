"""Table B1 (tab:scores): mean +/- standard deviation over the 16 states of each setting of the box metrics and the
N^2 error.

Box metrics (`ocean.box_means`): volume-weighted (e1t e2t e3t_0) mean T [°C] and S [g kg-1] over the Bottom Water box
(below 1500 m, or poleward of 30°) and the Deep Water box (500 m to 1500 m, within 30° of the equator), the depth of a
cell being its gdept_0; for the generated states, given as the bias to the mean of the data. N^2 error
(`ocean.n2_error`): % of the ocean volume. Mean and standard deviation (ddof 1) are rounded to one decimal.

Reads: optimal/{data, none, none_border0, <PAPER_DENSITY_RUN>, zero_mean_border0}.
Writes: tabB1_scores.tex.
"""
import pandas as pd

import loading
import ocean
from plotting import NAMES, save_tex

ROWS = [loading.DATA, loading.NONE, loading.BORDER, loading.DENSITY, loading.TS_MEAN]
COLUMNS = {('BW', 'toce'): r'BW T [$^\circ$C]', ('BW', 'soce'): r'BW S [g kg$^{-1}$]',
           ('DW', 'toce'): r'DW T [$^\circ$C]', ('DW', 'soce'): r'DW S [g kg$^{-1}$]',
           'n2': r'$N^2$ error [\%]'}


def scores(name):
    """Value of every column of COLUMNS for each state of the run `name`: {column: (member,)}."""
    grid = loading.grid_1deg()
    ds = loading.to_dataset(loading.load_run(name))
    return ocean.box_means(ds, grid) | {'n2': ocean.n2_error(ds, grid)}


def compute():
    """Mean and standard deviation of the scores of every row: {'means', 'stds': {run: {column: float}}}."""
    values = {name: scores(name) for name in ROWS}
    return {'means': {n: {c: v.mean() for c, v in values[n].items()} for n in ROWS},
            'stds': {n: {c: v.std(ddof=1) for c, v in values[n].items()} for n in ROWS}}


def table(computed):
    """LaTeX table of `computed`, the box metrics of the generated states as the bias to the data mean."""
    means, stds = computed['means'], computed['stds']

    def cell(name, column):
        """`mean $\\pm$ std` of one cell."""
        bias = means[loading.DATA][column] if isinstance(column, tuple) and name != loading.DATA else 0
        return rf'{round(means[name][column] - bias, 1) + 0.0:.1f} $\pm$ {stds[name][column]:.1f}'  # + 0.0: no -0.0

    frame = pd.DataFrame({label: [cell(n, c) for n in ROWS] for c, label in COLUMNS.items()},
                         index=[NAMES[n] for n in ROWS])
    print(frame.to_string())
    return frame.to_latex(column_format='l' + 'c' * len(COLUMNS))


def main():
    """Compute the table and save it."""
    sources = [loading.data_dir()] + [loading.run_dir(n) for n in ROWS[1:]]
    save_tex(table(compute()), 'tabB1_scores.tex', sources)


if __name__ == '__main__':
    main()
