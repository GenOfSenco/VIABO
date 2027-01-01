import io
import json
import os
import time
import warnings
import sys
from contextlib import redirect_stdout
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['NUMEXPR_NUM_THREADS'] = '4'
os.environ['PYTHONUTF8'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import torch
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines import HEBO, QLogNEHVI
from tasks import make
from viabo import VIABO

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'reproducibility' / 'results'
OUTPUT = RESULTS / 'reproduced_runs.jsonl'
TASKS = (
    ('engineering', 'srn'),
    ('engineering', 'tnk'),
    ('engineering', 'bnh'),
    ('engineering', 'cantilever'),
    ('stress', 's071'),
    ('stress', 's082'),
    ('stress', 's101'),
    ('stress', 's096'),
    ('unconstrained', 'branin_currin'),
    ('unconstrained', 'dtlz2'),
)
SEEDS = (200, 201)
BUDGET = 80
BATCH = 4
METHODS = ('VIABO', 'qLogNEHVI-ARD', 'HEBO-Full')


def make_optimizer(method, task, seed):
    if method == 'VIABO':
        return VIABO(dim=task.d, n_obj=task.m, bounds=np.column_stack([np.zeros(task.d), np.ones(task.d)]), seed=seed)
    if method == 'qLogNEHVI-ARD':
        return QLogNEHVI(task.d, task.m, seed)
    if method == 'HEBO-Full':
        return HEBO(task.d, task.m, seed)
    raise KeyError(method)


def run_one(suite, name, method, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    task = make(suite, name)
    lower, scale, calibration_front, _ = task.calibration()
    rng = np.random.default_rng(seed + 5678)
    initial = qmc.Sobol(task.d, scramble=True, seed=seed).random_base2(3)
    started = time.perf_counter()
    optimizer = make_optimizer(method, task, seed)
    elapsed = time.perf_counter() - started
    points = []
    values = []
    feasible = []
    fallbacks = 0

    def observe(batch):
        nonlocal elapsed
        objective, ok = task.evaluate(batch, rng)
        normalized = (objective - lower) / scale
        normalized[~ok] = np.nan
        started = time.perf_counter()
        optimizer.tell(batch, normalized, ~ok)
        elapsed += time.perf_counter() - started
        points.extend(batch)
        values.extend(normalized)
        feasible.extend(ok)

    observe(initial)
    while len(points) < BUDGET:
        count = min(BATCH, BUDGET - len(points))
        started = time.perf_counter()
        with redirect_stdout(io.StringIO()):
            candidates = np.asarray(optimizer.ask(count), dtype=float)
        elapsed += time.perf_counter() - started
        if candidates.shape != (count, task.d) or not np.isfinite(candidates).all():
            raise ValueError(f'Invalid ask result: {candidates.shape}')
        candidates = np.clip(candidates, 0.0, 1.0)
        prior = list(points)
        for index in range(count):
            if np.min(np.max(np.abs(np.asarray(prior) - candidates[index]), axis=1)) < 1e-8:
                candidates[index] = rng.random(task.d)
                fallbacks += 1
            prior.append(candidates[index].copy())
        observe(candidates)

    observed = np.asarray(values)
    ok = np.asarray(feasible, dtype=bool)
    good = observed[ok]
    front = good[NonDominatedSorting().do(good, only_non_dominated_front=True)] if len(good) else good
    reference = np.full(task.m, 1.2)
    hv = float(HV(ref_point=reference)(front)) if len(front) and np.any((front < reference).all(axis=1)) else 0.0
    return {
        'key': [suite, name, method, BUDGET, seed, BATCH],
        'status': 'ok',
        'HV': hv,
        'feasHV': hv * float(ok.mean()),
        'fail': float(1.0 - ok.mean()),
        'n_ok': int(ok.sum()),
        'Pareto': int(len(front)),
        'sec': float(elapsed),
        'duplicate_fallbacks': fallbacks,
    }


def load_completed():
    done = {}
    if OUTPUT.exists():
        with OUTPUT.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    done[tuple(row['key'])] = row
                except (ValueError, KeyError):
                    continue
    return done


def summarize(rows):
    lookup = {tuple(row['key']): row for row in rows if row.get('status') == 'ok'}
    paired_keys = []
    for suite, name in TASKS:
        for seed in SEEDS:
            keys = [(suite, name, method, BUDGET, seed, BATCH) for method in METHODS]
            if all(key in lookup for key in keys):
                paired_keys.append(keys)
    print(f'\nMatched configurations: {len(paired_keys)} / {len(TASKS) * len(SEEDS)}')
    for method in METHODS:
        pairs = [lookup[keys[METHODS.index(method)]] for keys in paired_keys]
        all_rows = [row for row in rows if row.get('status') == 'ok' and row['key'][2] == method]
        if not pairs or not all_rows:
            print(f'{method}: no complete runs')
            continue
        print(f"{method}: feasHV={np.mean([row['feasHV'] for row in pairs]):.4f}, fail={np.mean([row['fail'] for row in all_rows]):.3f}, sec={np.mean([row['sec'] for row in all_rows]):.2f}")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    done = load_completed()
    with OUTPUT.open('a', encoding='utf-8') as stream:
        for suite, name in TASKS:
            for seed in SEEDS:
                for method in METHODS:
                    key = (suite, name, method, BUDGET, seed, BATCH)
                    if key in done and done[key].get('status') == 'ok':
                        continue
                    started = time.perf_counter()
                    try:
                        row = run_one(suite, name, method, seed)
                    except Exception as error:
                        row = {'key': list(key), 'status': 'error', 'error': repr(error)}
                    stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                    stream.flush()
                    done[key] = row
                    if row['status'] == 'ok':
                        print(f"{suite}/{name} seed={seed} {method}: feasHV={row['feasHV']:.4f} fail={row['fail']:.3f} sec={row['sec']:.2f} wall={time.perf_counter()-started:.1f}s", flush=True)
                    else:
                        print(f"{suite}/{name} seed={seed} {method}: {row['error']}", flush=True)
    summarize(list(done.values()))


if __name__ == '__main__':
    main()
