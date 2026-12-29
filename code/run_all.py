"""Run the complete analysis: logs -> per-run values -> results, figures, and tables.

Usage (from this folder): python -X utf8 run_all.py [number of parallel processes, default 4]
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
# The steps of one stage do not depend on each other. analyze.py and m2 read each other's output: the stored results serve
# as the first pass.
STAGES = [
    [["extract_runs.py", "data/nbtext", "data/runs_extracted.json"]],
    [["analysis/m0_decision_threshold.py"], ["analysis/m0_duplicate_audit.py"], ["analysis/m0_exchangeability.py"], ["analysis/m1_spectrum.py"]],
    [["analysis/m9_table_cells.py"], ["analyze.py"], ["figure_architecture.py", "../figures"]],
    [["analysis/m2_stopping.py"], ["analysis/m3_failures.py"], ["analysis/m4_conformal.py"], ["analysis/m5_calibration.py"],
     ["analysis/m6_uncertainty_bestk.py"], ["analysis/m8_followups.py"], ["analysis/m10_additional_analyses.py", "-q"]],
    [["analysis/m7_external_paired.py"], ["make_tables.py"]],
]


def run(step):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-X", "utf8", *step], cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    print(f"{step[0]:42s} {'ok' if r.returncode == 0 else 'FAILED'}  {time.time() - t0:6.1f} s", flush=True)
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
    return r.returncode


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "..", "figures", "analysis"), exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for stage in STAGES:
            if any(list(pool.map(run, stage))):
                sys.exit(1)
