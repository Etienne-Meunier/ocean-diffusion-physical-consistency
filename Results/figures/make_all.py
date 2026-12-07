"""Make every figure and table of the paper, in paper order: `python make_all.py [name ...]`, the names being script
names without `.py` (default: all of SCRIPTS). Each script runs in its own process; the failures are listed at the
end and make the exit status non-zero."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ['fig01_fields', 'fig02_density_unconstrained', 'fig03_constraint_strength', 'fig04_density_constraints',
           'fig05_n2_sections', 'fig06_state', 'fig07_drift_spatial', 'fig08_drift_vs_n2_error',
           'fig09_density_aposteriori', 'fig10_amoc', 'fig11_mld', 'figB1_boxes', 'tabB1_scores', 'figC1_ts_histograms']


def main():
    """Run the scripts named on the command line, or all of SCRIPTS."""
    failed = []
    for name in sys.argv[1:] or SCRIPTS:
        start = time.time()
        print(f'=== {name}', flush=True)
        if subprocess.run([sys.executable, str(HERE / f'{name}.py')], cwd=HERE).returncode:
            failed.append(name)
        print(f'=== {name}: {time.time() - start:.0f} s', flush=True)
    if failed:
        sys.exit(f'Failed: {", ".join(failed)}')


if __name__ == '__main__':
    main()
