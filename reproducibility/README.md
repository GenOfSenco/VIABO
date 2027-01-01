# VIABO benchmark reproducibility

This package reruns the blind evaluation reported in the repository README and regenerates a side-by-side comparison from published per-run records and the new run.

## Contents

- `benchmark/run_benchmark.py`: resumable runner for the 10 blind tasks, three methods, two seeds, budget 80, and batch size 4.
- `benchmark/tasks.py`: task definitions and fixed calibration procedure.
- `benchmark/baselines.py`: qLogNEHVI-ARD and HEBO-Full adapters.
- `results/protocol.json`: run design, pairing, metrics, and timing scope.
- `results/published_reference_runs.jsonl`: original per-run values used for the published README numbers.
- `results/reproduced_runs.jsonl`: fresh results from the runnable benchmark.
- `reports/reproduction_check.csv`: published and reproduced metrics side by side.
- `reports/final_blind_comparison.png`: comparison chart.
- `source/summarize_results.py`: rebuilds the summary tables and chart.

The VIABO method imports the frozen repository-level `viabo.py`. All paths are resolved relative to this repository. No local project path is required.

## Run the benchmark

Use Python 3.11. From the repository root:

```powershell
python -m pip install -r reproducibility/environment/requirements-benchmark.txt
python reproducibility/benchmark/run_benchmark.py
python reproducibility/source/summarize_results.py
```

The full run contains 60 configurations. Each result is flushed to `results/reproduced_runs.jsonl`; restarting the command skips successful configurations already present and retries failed ones.

## Protocol

The held-out tasks are SRN, TNK, BNH, cantilever, stress cases s071, s082, s101, s096, Branin-Currin, and DTLZ2. Seeds are 200 and 201. Each method receives the same scrambled Sobol initial design of eight points and the same objective-evaluation RNG seeded with `seed + 5678`. Objectives are calibrated using a fixed independent 2048-point sample. Optimizers receive normalized inputs, normalized feasible objectives, binary failure labels, and NaN objective rows on failure.

`feasHV` uses configurations matched across all methods; the qLogNEHVI-ARD error on s096/seed 200 leaves 19 matched configurations. Failure rate and runtime average all successful runs of each method. Runtime includes optimizer construction and ask/tell calls; it excludes objective evaluation, calibration, library imports, and frozen model loading. Reference point is `[1.2] * M` in calibrated objective space.

## Reproduction check

The fresh run produced 59 successful records and the same qLogNEHVI-ARD error as the published run. Matched `feasHV` was VIABO `1.3889` vs published `1.4042`, qLogNEHVI-ARD `1.3215` vs `1.3773`, and HEBO-Full `1.2132` vs `1.2430`. Failure rates were close: `0.189` vs `0.177`, `0.203` vs `0.202`, and `0.201` vs `0.203`, respectively.

Observed runtimes were higher on this run: `0.83 s` vs `0.37 s` for VIABO, `138.70 s` vs `101.77 s` for qLogNEHVI-ARD, and `39.81 s` vs `18.34 s` for HEBO-Full. The recorded objective-quality and failure results are in the same range, while runtime is machine and software dependent. The CSV and PNG preserve these differences instead of replacing the new run with published values.
