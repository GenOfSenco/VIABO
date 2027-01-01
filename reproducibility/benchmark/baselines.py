import time
import numpy as np
from scipy.stats import qmc
N_BUDGET = 80

def _fit_ard_gp(tx, ty, maxiter=35, noise_bounds=(1e-06, 0.01)):
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.constraints import Interval
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.mlls import ExactMarginalLogLikelihood
    d = tx.shape[-1]
    covar = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d, lengthscale_constraint=Interval(0.005, 4.0)))
    lik = GaussianLikelihood(noise_constraint=Interval(noise_bounds[0], noise_bounds[1]))
    model = SingleTaskGP(tx, ty, covar_module=covar, likelihood=lik, outcome_transform=Standardize(m=1))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    try:
        fit_gpytorch_mll(mll, optimizer_kwargs={'options': {'maxiter': maxiter}})
    except Exception:
        pass
    return model

def _fit_ard_gpc(x, c, seed):
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    d = x.shape[1]
    if len(c) < 4 or len(np.unique(c)) < 2:
        return None
    gpc = GaussianProcessClassifier(kernel=ConstantKernel(4.0, (0.5, 50.0)) * RBF(np.full(d, 0.25 * np.sqrt(d)), (0.02, 10.0)), n_restarts_optimizer=0, max_iter_predict=50, random_state=seed)
    try:
        gpc.fit(x, c.astype(int))
        return gpc
    except Exception:
        gpc_fb = GaussianProcessClassifier(kernel=ConstantKernel(8.0, constant_value_bounds='fixed') * RBF(0.22 * np.sqrt(d), length_scale_bounds='fixed'), optimizer=None, max_iter_predict=50)
        gpc_fb.fit(x, c.astype(int))
        return gpc_fb

class QLogNEHVI:

    def __init__(self, d, m, seed):
        self.d, self.m, self.seed = (d, m, seed)
        self.r = np.random.default_rng(seed)
        self.x, self.y, self.c = ([], [], [])
        self._t_start = time.perf_counter()

    def tell(self, x, y, failed):
        self.x.extend(x)
        self.y.extend(y)
        self.c.extend(~np.asarray(failed, bool))

    def ask(self, n):
        import torch
        from botorch.models import ModelListGP
        from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
        from botorch.acquisition.multi_objective.utils import get_default_partitioning_alpha
        from botorch.sampling.normal import SobolQMCNormalSampler
        from botorch.optim import optimize_acqf
        t_s = time.perf_counter()
        x = np.asarray(self.x, float)
        y = np.asarray(self.y, float)
        c = np.asarray(self.c, bool)
        bounds = torch.stack([torch.zeros(self.d), torch.ones(self.d)]).to(dtype=torch.double)
        has_fail = not bool(c.all())
        n_ok = int(c.sum())
        gpc = _fit_ard_gpc(x, c, self.seed) if has_fail else None
        if n_ok < 2:
            if gpc is None:
                return self.r.random((n, self.d))
            pool = qmc.Sobol(self.d, scramble=True, seed=self.seed + len(x)).random(512)
            p = gpc.predict_proba(pool)[:, 1]
            dist_h = np.min(np.max(np.abs(pool[:, None] - x[None]), axis=-1), axis=1)
            p = np.where(dist_h > 1e-06, p, -1.0)
            out = []
            for _ in range(n):
                j = int(np.argmax(p))
                out.append(pool[j])
                p -= 0.1 * np.exp(-((pool - pool[j]) ** 2).mean(1) / 0.004)
                p[j] = -1e+30
            return np.clip(np.asarray(out), 0.0, 1.0)
        tx_ok = torch.tensor(x[c], dtype=torch.double)
        ty_ok = torch.tensor(-y[c], dtype=torch.double)
        obj_models = [_fit_ard_gp(tx_ok, ty_ok[:, j:j + 1]) for j in range(self.m)]
        model = ModelListGP(*obj_models)
        ref_point = (ty_ok.min(0).values - 0.1).tolist()
        alpha = max(0.1, float(get_default_partitioning_alpha(self.m))) if self.m >= 4 else float(get_default_partitioning_alpha(self.m))
        n_mc = 16 if self.m >= 4 else 32
        sampler = SobolQMCNormalSampler(torch.Size([n_mc]), seed=self.seed + len(x))
        acq = qLogNoisyExpectedHypervolumeImprovement(model=model, ref_point=ref_point, X_baseline=tx_ok, sampler=sampler, prune_baseline=True, alpha=alpha)
        elapsed_run = time.perf_counter() - self._t_start
        if not has_fail and elapsed_run < 160.0:
            try:
                cand, _ = optimize_acqf(acq_function=acq, bounds=bounds, q=n, num_restarts=4, raw_samples=128, sequential=True, options={'maxiter': 30, 'batch_limit': 5})
                dt_s = time.perf_counter() - t_s
                if dt_s >= 3.0:
                    print(f'    [qLog {len(x):2d}/{N_BUDGET} ok={n_ok:2d} opt-free] {dt_s:.1f}s', flush=True)
                return np.clip(cand.detach().cpu().numpy(), 0.0, 1.0)
            except Exception:
                pass
        parts = []
        if elapsed_run < 150.0:
            try:
                cand, _ = optimize_acqf(acq_function=acq, bounds=bounds, q=n, num_restarts=4, raw_samples=128, sequential=True, options={'maxiter': 25, 'batch_limit': 5})
                parts.append(np.clip(cand.detach().cpu().numpy(), 0.0, 1.0))
            except Exception:
                pass
        picks = self.r.choice(np.flatnonzero(c), size=256)
        local = 1.0 - np.abs(np.mod(x[picks] + self.r.normal(0, 0.07, (256, self.d)), 2.0) - 1.0)
        parts.append(local)
        parts.append(qmc.Sobol(self.d, scramble=True, seed=self.seed + len(x)).random(256))
        pool = np.vstack(parts)
        with torch.no_grad():
            vals = np.concatenate([acq(torch.tensor(a[:, None], dtype=torch.double)).cpu().numpy() for a in np.array_split(pool, max(1, len(pool) // 32))])
        vals = np.nan_to_num(vals, nan=-1000000.0, neginf=-1000000.0, posinf=1000000.0)
        if gpc is not None:
            p_feas = np.clip(gpc.predict_proba(pool)[:, 1], 1e-08, 1.0)
        else:
            p_feas = np.full(len(pool), (float(c.sum()) + 1.0) / (len(c) + 2.0))
        score = vals + 2.0 * np.log(p_feas)
        distinct = np.min(np.max(np.abs(pool[:, None] - x[None]), axis=-1), axis=1) > 1e-06
        safe = distinct & (p_feas >= 0.5)
        if int(safe.sum()) >= max(n, 4):
            score = np.where(safe, score, -1e+20)
        else:
            score = np.where(distinct, score, -1e+20)
        out = []
        for _ in range(n):
            j = int(np.argmax(score))
            if score[j] <= -1e+19:
                out.append(self.r.random(self.d))
            else:
                out.append(pool[j])
                score -= 0.25 * np.exp(-((pool - pool[j]) ** 2).mean(1) / 0.004)
                score[j] = -1e+30
        dt_s = time.perf_counter() - t_s
        if dt_s >= 3.0:
            mode = 'opt+ard' if elapsed_run < 150.0 else 'pool+ard'
            print(f'    [qLog {len(x):2d}/{N_BUDGET} ok={n_ok:2d} {mode}] {dt_s:.1f}s', flush=True)
        return np.clip(np.asarray(out), 0.0, 1.0)

class HEBO:

    def __init__(self, d, m, seed):
        self.d, self.m, self.seed = (d, m, seed)
        self.r = np.random.default_rng(seed)
        self.x, self.y, self.c = ([], [], [])
        self.hebo = None
        self.hebo_n = 0

    def tell(self, x, y, failed):
        self.x.extend(x)
        self.y.extend(y)
        self.c.extend(~np.asarray(failed, bool))

    def ask(self, n):
        import pandas as pd
        from hebo.design_space.design_space import DesignSpace
        from hebo.optimizers.general import GeneralBO
        t_s = time.perf_counter()
        x = np.asarray(self.x, float)
        y = np.asarray(self.y, float)
        c = np.asarray(self.c, bool)
        if self.hebo is None:
            self.cols = [f'x{i}' for i in range(self.d)]
            space = DesignSpace().parse([dict(name=k, type='num', lb=0.0, ub=1.0) for k in self.cols])
            self.hebo = GeneralBO(space, num_obj=self.m, rand_sample=max(2, min(8, self.d + 1)), model_name='multi_task', evo_pop=48, evo_iters=20)
        ids = np.flatnonzero(c)
        new = ids[ids >= self.hebo_n]
        if len(new):
            self.hebo.observe(pd.DataFrame(x[new], columns=self.cols), y[new])
        self.hebo_n = len(x)
        proposed = self.hebo.suggest(n_suggestions=n)[self.cols].to_numpy(float) if len(ids) else self.r.random((n, self.d))
        if c.all():
            return np.clip(proposed, 0.0, 1.0)
        gpc = _fit_ard_gpc(x, c, self.seed)
        if gpc is None:
            return np.clip(proposed, 0.0, 1.0)
        pool = [proposed, self.r.random((384, self.d))]
        if c.any():
            picks = self.r.choice(np.flatnonzero(c), 256)
            pool.append(np.clip(x[picks] + self.r.normal(0, 0.07, (256, self.d)), 0, 1))
        pool = np.vstack(pool)
        p = gpc.predict_proba(pool)[:, 1]
        dist = ((pool[:, None] - proposed[None]) ** 2).mean(-1).min(1)
        score = 3.0 * np.log(p.clip(1e-08)) - dist / 0.04
        out = []
        for _ in range(n):
            j = int(np.argmax(score))
            out.append(pool[j])
            score -= 0.1 * np.exp(-((pool - pool[j]) ** 2).mean(1) / 0.003)
            score[j] = -1e+30
        dt_s = time.perf_counter() - t_s
        if dt_s >= 5.0:
            print(f'    [HEBO {len(x):2d}/{N_BUDGET}] {dt_s:.1f}s', flush=True)
        return np.clip(np.asarray(out), 0.0, 1.0)
