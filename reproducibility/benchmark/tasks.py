import numpy as np

class Task:

    def __init__(self, suite, name, lo, hi, m, raw, meta=None):
        self.suite, self.name, self.lo, self.hi, self.m, self.raw = (suite, name, np.asarray(lo, float), np.asarray(hi, float), m, raw)
        self.d = len(self.lo)
        self.meta = meta or {}

    def evaluate(self, u, rng):
        x = self.lo + np.asarray(u) * (self.hi - self.lo)
        y, g = self.raw(np.atleast_2d(x), rng)
        y = np.asarray(y, float).reshape(-1, self.m)
        g = np.asarray(g, float).reshape(len(y), -1)
        ok = np.isfinite(y).all(1) & np.isfinite(g).all(1) & (g <= 0).all(1)
        y[~ok] = np.nan
        return (y, ok)

    def calibration(self):
        u = np.random.default_rng(81273).random((2048, self.d))
        y, g = self.raw(self.lo + u * (self.hi - self.lo), np.random.default_rng(456))
        y = np.asarray(y, float).reshape(-1, self.m)
        g = np.asarray(g, float).reshape(len(y), -1)
        finite = np.isfinite(y).all(1)
        ok = finite & np.isfinite(g).all(1) & (g <= 0).all(1)
        from scipy.spatial import cKDTree
        cc = ok[:256].astype(float)
        z = cc - cc.mean()
        if np.dot(z, z) > 1e-12:
            ix = cKDTree(u[:256]).query(u[:256], k=6)[1][:, 1:]
            self.meta['moran_I'] = float(np.mean(z[:, None] * z[ix]) / np.mean(z * z))
        else:
            self.meta['moran_I'] = 0.0
        self.meta['p_fail_observed'] = float(1 - ok.mean())
        pool = y[ok] if ok.sum() >= 20 else y[finite]
        if not len(pool):
            raise ValueError('No finite calibration')
        lo = np.quantile(pool, 0.01, axis=0)
        scale = np.maximum(np.quantile(pool, 0.99, axis=0) - lo, 1e-09)
        return (lo, scale, (y[ok] - lo) / scale, float(1 - ok.mean()))

def pymoo_task(suite, name, problem):
    from pymoo.problems import get_problem
    base, *level = problem.split(':')
    difficulty_key = 'difficulty_factors' if base in ('dascmop7', 'dascmop8', 'dascmop9') else 'difficulty'
    p = get_problem(base, **{difficulty_key: int(level[0])} if level else {})

    def raw(x, rng):
        out = p.evaluate(x, return_as_dictionary=True)
        return (out['F'], out.get('G', np.zeros((len(x), 0))))
    return Task(suite, name, p.xl, p.xu, p.n_obj, raw)

def engineering(name):
    if name in ('srn', 'tnk', 'bnh'):
        return pymoo_task('engineering', name, name)
    if name == 'cantilever':
        from pymoo.problems import get_problem
        p = get_problem('cantilevered_beam')

        def raw(x, rng):
            out = p.evaluate(x, return_as_dictionary=True)
            b1, h1, b2, height = x.T
            inertia = b2 * (height - 2 * h1) ** 3 / 12 + 2 * (b1 * h1 ** 3 / 12 + b1 * h1 * (height - h1) ** 2 / 4)
            return np.column_stack([out['F'].reshape(-1), 1000 * 36 ** 3 / (3 * 1e7 * inertia)]), out['G']

        return Task('engineering', name, p.xl, p.xu, 2, raw)
    raise KeyError(name)

def unconstrained(name):
    if name == 'branin_currin':
        from botorch.test_functions.multi_objective import BraninCurrin
        import torch
        problem = BraninCurrin()

        def raw(x, rng):
            with torch.no_grad():
                values = problem(torch.as_tensor(x, dtype=torch.double)).numpy()
            return values, np.zeros((len(x), 0))

        return Task('unconstrained', name, problem.bounds[0].numpy(), problem.bounds[1].numpy(), problem.num_objectives, raw)
    if name == 'dtlz2':
        return pymoo_task('unconstrained', name, name)
    raise KeyError(name)

def stress(index):
    r = np.random.default_rng(3000 + index)
    D = np.random.default_rng(11).permutation(np.tile([2, 5, 10, 20, 30], 24))[index]
    M = np.random.default_rng(12).permutation(np.tile([2, 3, 4], 40))[index]
    pf = np.random.default_rng(13).permutation(np.tile([0.15, 0.45, 0.7, 0.9], 30))[index]
    top = np.random.default_rng(14).permutation(np.tile(np.arange(7), 18))[:120][index]
    anis = bool(index % 2)
    d = int(D)
    m = int(M)
    centers = r.uniform(0.1, 0.9, (m, d))
    rot = np.linalg.qr(r.normal(size=(d, d)))[0]
    scales = np.geomspace(1, 1000, d) if anis else np.ones(d)
    scales = scales / scales.max() if anis else scales
    centers2 = r.uniform(0.1, 0.9, (4, d))
    w = r.normal(size=(d, 3)) / np.sqrt(d)
    phase = r.uniform(0, 6, 3)

    def score(x):
        u = (x - 0.5) @ rot
        v = np.sin(8 * u @ w + phase)
        if top == 0:
            return np.sum((u * scales) ** 2, axis=1)
        if top == 1:
            return np.min(np.sum(((x[:, None] - centers2) * scales) ** 2, axis=-1), axis=1)
        if top == 2:
            return abs(v[:, 0])
        if top == 3:
            return np.maximum(-v[:, 0] * v[:, 1], -v[:, 2])
        if top == 4:
            return np.mean((x - centers[0]) ** 2, axis=1) + 0.1 * v[:, 0]
        return v[:, 0] + 0.3 * v[:, 1]
    q = np.quantile(score(r.random((4096, d))), 1 - pf)

    def raw(x, rng):
        y = np.sum(((x[:, None] - centers) @ rot * scales) ** 2, axis=-1)
        ok = score(x) <= q
        if top == 5:
            ok = ok ^ (rng.random(len(x)) < 0.1)
        if top == 6:
            ok = rng.random(len(x)) >= pf
        return (y, (~ok).astype(float)[:, None])
    meta = dict(D=d, M=m, p_fail=float(pf), topology=int(top), anisotropic=anis, stochastic=bool(top in (5, 6)))
    return Task('stress', f's{index:03d}', np.zeros(d), np.ones(d), m, raw, meta)

def make(suite, name):
    if suite == 'engineering':
        return engineering(name)
    if suite == 'stress':
        return stress(int(name[1:]))
    if suite == 'unconstrained':
        return unconstrained(name)
    raise KeyError((suite, name))
