from collections import deque
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr
from scipy.stats import qmc

__all__ = ["VIABO", "optimize", "pareto_mask"]

def _reflect(z): return 1.0 - np.abs(np.mod(z, 2.0) - 1.0)
def _sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
def _dist(a, b): return np.sqrt(np.maximum((a * a).sum(1, keepdims=True) + (b * b).sum(1) - 2.0 * (a @ b.T), 0.0))
def _rbf(a, b, ell, s=8.0): return s * np.exp(-0.5 * (_dist(a, b) ** 2) / max(ell * ell, 1e-9))
def _dom(a, b): return bool(np.all(a <= b) and np.any(a < b))

def _matern52(a, b, ell):
    r = np.sqrt(5.0) * _dist(a, b) / max(ell, 1e-6)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)

def _tcheb(y, w, rho=0.05):
    y, w = np.asarray(y, float).ravel(), np.asarray(w, float).ravel()
    return float(np.max(w * y) + rho * np.dot(w, y))

def pareto_mask(y):
    y = np.atleast_2d(np.asarray(y, float))
    keep = np.all(np.isfinite(y), axis=1)
    for i in range(len(y)):
        if keep[i] and np.any(np.all(y[keep] <= y[i], axis=1) & np.any(y[keep] < y[i], axis=1)):
            keep[i] = False
    return keep

def _phase(fh, ph):
    if len(fh) < 8 or len(ph) < 8: return "converging"
    fa = np.array(list(fh)[-20:])
    mn = np.array([np.linalg.norm(p) for p in list(ph)[-20:]])
    mm = float(mn.mean()) + 1e-12
    if float(mn.var()) / (mm * mm + 1e-8) > 0.1: return "oscillating"
    if len(fa) > 1 and float(np.polyfit(np.arange(len(fa)), fa, 1)[0]) < -1e-6: return "converging"
    if float(fa.max() - fa.min()) < 1e-6: return "saddle" if mm > 0.01 else "plateau"
    return "converging"

def _laplace_gpc(x, c, xs, d):
    cf, n = c.astype(float), len(c)
    if n < 4 or len(np.unique(cf)) < 2: return np.full(len(xs), (cf.sum() + 1.0) / (n + 2.0))
    eye, best_lml, best = np.eye(n), -np.inf, None
    for mult in (0.14, 0.22, 0.36):
        ell = mult * np.sqrt(d)
        km, f, ok = _rbf(x, x, ell) + 1e-6 * eye, np.zeros(n), True
        for _ in range(7):
            p = _sigmoid(f)
            sw = np.sqrt(np.maximum(p * (1.0 - p), 1e-9))
            try: chol = cho_factor(eye + (sw[:, None] * km) * sw[None, :], lower=True, check_finite=False)
            except Exception: ok = False; break
            b = (sw * sw) * f + (cf - p)
            a = b - sw * cho_solve(chol, sw * (km @ b), check_finite=False)
            fn = km @ a
            if np.max(np.abs(fn - f)) < 1e-4: f = fn; break
            f = fn
        if not ok: continue
        p = _sigmoid(f)
        ll = float(np.sum(cf * np.log(p + 1e-12) + (1.0 - cf) * np.log(1.0 - p + 1e-12)))
        lml = -0.5 * float(a @ f) + ll - float(np.sum(np.log(np.maximum(np.diag(chol[0]), 1e-12))))
        if lml > best_lml:
            best_lml, ks = lml, _rbf(x, xs, ell)
            v = np.linalg.solve(chol[0], sw[:, None] * ks)
            best = _sigmoid((ks.T @ a) / np.sqrt(1.0 + (np.pi / 8.0) * np.maximum(8.0 - (v * v).sum(0), 0.0)))
    return best if best is not None else np.full(len(xs), (cf.sum() + 1.0) / (n + 2.0))

def _matern_loocv(xo, yo, xs, d):
    n, m = yo.shape
    mu, sd, noise, eye, cache = np.zeros((len(xs), m)), np.ones((len(xs), m)), 2e-3, np.eye(n), []
    for mult in (0.12, 0.20, 0.30, 0.45, 0.65):
        ell = mult * np.sqrt(d)
        try:
            chol = cho_factor(_matern52(xo, xo, ell) + noise * eye, lower=True, check_finite=False)
            cache.append((ell, chol, cho_solve(chol, eye, check_finite=False)))
        except Exception: continue
    if not cache:
        return np.broadcast_to(yo.mean(0), mu.shape).copy(), np.broadcast_to(np.maximum(yo.std(0), 1e-4), sd.shape).copy()
    ksc = {ell: _matern52(xo, xs, ell) for ell, _, _ in cache}
    for j in range(m):
        yj = yo[:, j]
        ym, ys = float(yj.mean()), float(yj.std())
        if ys < 1e-8: mu[:, j], sd[:, j] = ym, 1e-4; continue
        yn, best_err, best = (yj - ym) / ys, np.inf, None
        for ell, chol, ki in cache:
            a = ki @ yn
            err = float(np.mean((a / np.maximum(np.diag(ki), 1e-12)) ** 2))
            if err < best_err: best_err, best = err, (ell, chol, a)
        ell, chol, a = best
        ks = ksc[ell]
        v = np.linalg.solve(chol[0], ks)
        mu[:, j] = ym + ys * (ks.T @ a)
        sd[:, j] = ys * np.sqrt(np.maximum(1.0 + noise - (v * v).sum(0), 1e-8))
    return mu, sd

class _Region:
    def __init__(self, d, m, seed, weights):
        self.d, self.m, self.weights = d, m, weights / weights.sum()
        self.rng, self.zo = np.random.default_rng(seed), np.random.default_rng(seed)
        k = max(4, min(30, int(4 * np.log10(d + 1) + 2)))
        self.B = np.linalg.qr(self.zo.standard_normal((d, k)))[0][:, :k]
        self.theta = np.full(d, 0.5)
        self.best_th, self.m1, self.v2 = self.theta.copy(), np.zeros(d), np.zeros(d)
        self.t = self.ps = self.succ = self.fstreak = self.tc = 0
        self.best_f = self.best_s = np.inf
        self.length = 1.0
        self.fh, self.ph = deque(maxlen=50), deque(maxlen=30)
        self.X, self.Y, self.F, self.ax, self.ay, self.ok, self.bad = [], [], [], [], [], [], []

    def _mk(self, x):
        told = self.ok + self.bad
        if not told: return 0.5
        dd = np.linalg.norm(np.asarray(told) - x, axis=1)
        k = min(8, len(dd))
        return sum(1 for i in np.argpartition(dd, k - 1)[:k] if i < len(self.ok)) / float(k)

    def _fp(self, x):
        return 0.0 if not self.bad else float(np.exp(-float(np.linalg.norm(np.asarray(self.bad) - x, axis=1).min()) / (0.12 + 1e-12)))

    def _sc(self, y, fail):
        return 2.5 if (fail or not np.all(np.isfinite(y))) else _tcheb(y, self.weights)

    def _unit(self):
        u = self.rng.standard_normal(self.d)
        return u / (np.linalg.norm(u) + 1e-12)

    def _nudge(self, x):
        if not self.bad: return x
        fa = np.asarray(self.bad)
        nf = fa[np.argmin(np.linalg.norm(fa - x, axis=1))]
        dd = np.linalg.norm(x - nf)
        if dd > 0.24: return x
        s = 0.09 * (1.0 - dd / (0.24 + 1e-12))
        x = x + s * ((x - nf) / (dd + 1e-12))
        if self.ok: x = x + 0.16 * (self.ok[int(np.argmax([self._mk(o) for o in self.ok]))] - x)
        return np.clip(x, 0.0, 1.0)

    def _center(self):
        if self.ay: return self.ax[int(np.argmin([_tcheb(y, self.weights) - 0.22 * self._mk(x) for x, y in zip(self.ax, self.ay)]))].copy()
        if self.ok: return self.ok[int(np.argmax([self._mk(x) for x in self.ok]))].copy()
        return self.theta.copy()

    def _pick_ok(self):
        w = np.maximum([self._mk(x) for x in self.ok], 0.05) ** 2
        return self.ok[int(self.rng.choice(len(self.ok), p=w / w.sum()))].copy()

    def ask(self, n):
        self.theta, scale = self._center(), 0.12 + 0.10 * self.length
        xs = [np.clip(self.theta, 0.0, 1.0)]
        for i in range(1, n):
            if i % 3 == 0:
                x = np.clip(self._pick_ok() + 0.14 * self._unit(), 0.0, 1.0) if (self.ok and self.rng.random() < 0.82) else self.rng.random(self.d)
            else:
                x = np.clip(self.theta + scale * self._unit() * (0.4 + 0.6 * self.rng.random()), 0.0, 1.0)
            xs.append(self._nudge(x))
        return np.asarray(xs[:n], float)

    def _zo_step(self, f):
        self.t += 1
        if self.ps >= 8 and np.isfinite(self.best_f):
            blk = self.best_th.copy()
            idx = self.zo.choice(self.d, size=min(max(1, int(0.02 * self.d)), self.d), replace=False)
            blk[idx] = np.clip(self.zo.choice([-1.0, 1.0], size=len(idx)), 0.0, 1.0)
            fb = float(f(blk))
            if fb < self.best_f:
                self.best_f, self.best_th, self.theta, self.ps = fb, blk.copy(), blk.copy(), 0
                self.fh.append(fb)
        mu_eff = (1e-3 * np.sqrt(self.d)) / (1.0 + 0.0003 * self.t)
        if self.t % 3 == 0 and np.linalg.norm(self.m1) > 1e-7:
            u = self.B @ self.zo.standard_normal(self.B.shape[1])
            u = 0.7 * (u / (np.linalg.norm(u) + 1e-12)) + 0.3 * (self.m1 / (np.linalg.norm(self.m1) + 1e-12))
        else:
            u = self.zo.standard_normal(self.d)
        u /= np.linalg.norm(u) + 1e-12
        fp, fm = float(f(self.theta + mu_eff * u)), float(f(self.theta - mu_eff * u))
        for val, sgn in ((fp, 1.0), (fm, -1.0)):
            if val < self.best_f: self.best_f, self.best_th = val, np.clip(self.theta + sgn * mu_eff * u, 0.0, 1.0)
        g = ((fp - fm) / (2.0 * mu_eff)) * u
        self.m1, self.v2 = 0.9 * self.m1 + 0.1 * g, 0.999 * self.v2 + 0.001 * (g * g)
        mh, vh = self.m1 / (1.0 - 0.9 ** self.t), self.v2 / (1.0 - 0.999 ** self.t)
        self.fh.append(min(fp, fm)); self.ph.append(self.B.T @ self.m1)
        ph, lr, noise = _phase(self.fh, self.ph), 0.05 / (1.0 + 0.0001 * self.t), 0.0
        if ph == "oscillating": lr *= 0.75
        elif ph == "saddle": lr *= 1.25
        elif ph == "plateau":
            self.ps += 1
            if self.ps >= 15: noise, self.ps = 0.04 * lr * self.zo.standard_normal(self.d), 0
        else: self.ps = 0
        self.theta = np.clip(self.theta - (lr * mh / (np.sqrt(vh) + 1e-8) + noise), 0.0, 1.0)
        if self.t % 4 == 0 and np.linalg.norm(self.m1) > 1e-6:
            mn = self.m1 / np.linalg.norm(self.m1)
            bo = mn - self.B @ (self.B.T @ mn)
            nb = np.linalg.norm(bo)
            if nb > 1e-4: self.B[:, (self.t // 4) % self.B.shape[1]] = bo / nb

    def tell(self, x, y, failed):
        self.tc += len(x)
        if self.tc % 8 < len(x):
            self.weights = np.maximum(self.rng.random(self.m), 0.05)
            self.weights /= self.weights.sum()
        improved, bs, bx = False, np.inf, self.theta
        for i in range(len(x)):
            if failed[i]: self.bad.append(x[i].copy())
            else:
                self.ok.append(x[i].copy())
                if np.all(np.isfinite(y[i])) and not any(_dom(yi, y[i]) for yi in self.ay):
                    kp = [j for j, yi in enumerate(self.ay) if not _dom(y[i], yi)]
                    self.ax = ([self.ax[j] for j in kp] + [x[i].copy()])[-200:]
                    self.ay = ([self.ay[j] for j in kp] + [y[i].copy()])[-200:]
            s = self._sc(y[i], bool(failed[i])) + 0.16 * self._fp(x[i])
            if s < bs: bs, bx = s, x[i]
            if s < self.best_s - 1e-6: self.best_s, self.best_f, self.best_th, improved = s, s, x[i].copy(), True
        if improved:
            self.succ, self.fstreak = self.succ + 1, 0
            if self.succ >= 3: self.length, self.succ = min(1.6, self.length * 1.4), 0
        else:
            self.fstreak, self.succ = self.fstreak + 1, 0
            if self.fstreak >= 10: self.length, self.fstreak = max(0.35, self.length * 0.75), 0
        self.bad, self.ok = self.bad[-200:], self.ok[-200:]
        rec = list(zip(self.X + list(x), self.Y + list(y), self.F + list(failed)))[-80:]

        def proxy(th):
            th, best, bd = np.asarray(th, float), 2.5, np.inf
            for rx, ry, rf in rec:
                dd = np.linalg.norm(th - rx)
                if dd < bd: bd, best = dd, self._sc(ry, rf)
            return best + 0.05 * bd + 0.18 * (1.0 - self._mk(th)) + 0.16 * self._fp(th)

        try: self.theta = bx.copy(); self._zo_step(proxy)
        except Exception: self.theta = bx.copy()
        for i in range(len(x)):
            self.X.append(x[i].copy()); self.Y.append(y[i].copy()); self.F.append(bool(failed[i]))

class VIABO:
    name = "VIABO"

    def __init__(self, dim, n_obj, bounds, seed=0, weights=None):
        self.d, self.m, self.seed = int(dim), int(n_obj), int(seed)
        b = np.asarray(bounds, float)
        if b.shape != (self.d, 2) or np.any(b[:, 1] <= b[:, 0]):
            raise ValueError(f"Expected bounds shape ({self.d}, 2) with hi > lo.")
        self.lo, self.hi = b[:, 0].copy(), b[:, 1].copy()
        self.span = np.maximum(self.hi - self.lo, 1e-12)
        self.r = np.random.default_rng(self.seed + 4242)
        self.base = _Region(self.d, self.m, self.seed, np.ones(self.m) / self.m if weights is None else np.asarray(weights, float))
        self.x, self.y, self.c = [], [], []

    def _to_unit(self, x): return np.clip((np.asarray(x, float) - self.lo) / self.span, 0.0, 1.0)
    def _from_unit(self, u): return self.lo + np.clip(np.asarray(u, float), 0.0, 1.0) * self.span

    def tell(self, x, y, failed=None):
        u, yy = np.atleast_2d(self._to_unit(x)), np.atleast_2d(np.asarray(y, float)).copy()
        if yy.shape[0] != u.shape[0] and yy.shape[1] == u.shape[0] and self.m == 1: yy = yy.T
        ff = ~np.all(np.isfinite(yy), axis=1) if failed is None else (np.asarray(failed, bool).ravel() | ~np.all(np.isfinite(yy), axis=1))
        yy[ff] = np.nan
        self.x.extend(u); self.y.extend(yy); self.c.extend(~ff)
        self.base.tell(u, yy, ff)

    def _pool(self, prop, x, y, c, fr):
        parts = [prop] + [_reflect(prop[self.r.integers(0, len(prop), 64)] + self.r.normal(0.0, s, (64, self.d))) for s in (0.05, 0.12)]
        if c.any():
            fi = np.flatnonzero(c)
            pi = fi[pareto_mask(y[fi])] if len(fi) >= 3 else fi
            parts.append(_reflect(x[self.r.choice(pi, 96)] + self.r.normal(0.0, 0.08, (96, self.d))))
        mg = 9 if fr < 0.05 else (8 if fr < 0.30 else 7)
        parts.append(qmc.Sobol(self.d, scramble=True, seed=self.seed + 77 * len(x)).random_base2(mg))
        return np.vstack(parts)

    def _ehvi(self, pool, mu, sd, yo, pf_raw, fr, hx, n):
        k, m = mu.shape
        yl, ys = yo.min(0), np.maximum(np.ptp(yo, axis=0), 1e-8)
        yon, mn, sn = (yo - yl) / ys, (mu - yl) / ys, np.maximum(sd / ys, 1e-5)
        nd = yon[pareto_mask(yon)]
        q = -0.15 + 1.25 * qmc.Sobol(m, scramble=True, seed=self.seed + len(hx)).random_base2(10)
        unc = q[~np.any(np.all(nd[:, None, :] <= q[None, :, :], axis=2), axis=0)]
        unc = nd - 0.05 if len(unc) == 0 else (unc[self.r.choice(len(unc), 256, replace=False)] if len(unc) > 256 else unc)
        pm = np.ones((k, len(unc)))
        for j in range(m): pm *= ndtr((unc[None, :, j] - mn[:, None, j]) / sn[:, None, j])
        pf = np.ones(k) if fr <= 1e-9 else np.clip(pf_raw, 1e-6, 1.0) ** (2.0 + 4.0 * float(np.clip(fr, 0.0, 1.0)))
        valid = np.min(np.max(np.abs(pool[:, None] - hx[None]), axis=-1), axis=1) >= 1e-6 if len(hx) else np.ones(k, bool)
        if fr >= 0.25 and valid.any():
            safe = valid & (pf_raw >= min(0.65, float(np.quantile(pf_raw[valid], 0.70))))
            if int(safe.sum()) >= max(n, 6): valid = safe
        wu, chosen = np.ones(len(unc)), []
        for _ in range(n):
            ehvi = pm @ wu
            sc = ehvi * pf
            if (not valid.any()) or float(sc[valid].max()) <= 1e-12: sc = pf_raw.copy() if fr > 1e-9 else ehvi
            sc = np.where(valid, sc, -1e30)
            j = int(np.argmax(sc))
            if sc[j] <= -1e29: break
            chosen.append(pool[j]); valid[j] = False; wu *= 1.0 - pm[j]
        return np.asarray(chosen, float) if chosen else pool[:n]

    def ask(self, n=4):
        prop = np.clip(np.asarray(self.base.ask(n), float), 0.0, 1.0)
        x, y, c = np.asarray(self.x, float), np.asarray(self.y, float), np.asarray(self.c, bool)
        if c.sum() < 6 or float(c.mean()) < 0.08: return self._from_unit(prop)
        try:
            fr = float(1.0 - c.mean())
            pool = self._pool(prop, x, y, c, fr)
            pf = np.ones(len(pool)) if fr <= 1e-9 else _laplace_gpc(x, c, pool, self.d)
            mu, sd = _matern_loocv(x[c], y[c], pool, self.d)
            ch = self._ehvi(pool, mu, sd, y[c], pf, fr, x, n)
            return self._from_unit(np.vstack([ch, prop[: n - len(ch)]]) if len(ch) < n else ch)
        except Exception: return self._from_unit(prop)

    def pareto_front(self):
        if not self.c or not any(self.c): return np.empty((0, self.d)), np.empty((0, self.m))
        c = np.asarray(self.c, bool)
        u, yy = np.asarray(self.x, float)[c], np.asarray(self.y, float)[c]
        mask = pareto_mask(yy)
        return self._from_unit(u[mask]), yy[mask].copy()

def optimize(func, bounds, n_evals=80, batch_size=4, n_init=8, seed=0, n_obj=None, batch_eval=True):
    b = np.asarray(bounds, float)
    d, lo, hi, n0 = b.shape[0], b[:, 0], b[:, 1], min(int(n_init), int(n_evals))
    x0 = lo + qmc.Sobol(d, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(max(n0, 2)))))[:n0] * (hi - lo)

    def call(xc):
        if batch_eval:
            out = func(xc)
            yy, ff = (out[0], np.asarray(out[1], bool).ravel()) if isinstance(out, tuple) and len(out) == 2 else (out, None)
            yy = np.atleast_2d(np.asarray(yy, float))
            return yy, (~np.all(np.isfinite(yy), axis=1) if ff is None else ff)
        ys, fs = [], []
        for row in xc:
            out = func(row)
            yi, fi = (out[0], bool(out[1])) if isinstance(out, tuple) and len(out) == 2 else (out, False)
            yi = np.atleast_1d(np.asarray(yi, float))
            ys.append(yi); fs.append(fi or not np.all(np.isfinite(yi)))
        return np.vstack(ys), np.asarray(fs, bool)

    y0, f0 = call(x0)
    opt = VIABO(d, int(n_obj) if n_obj is not None else y0.shape[1], b, seed=seed)
    opt.tell(x0, y0, f0)
    done = len(x0)
    while done < n_evals:
        k = min(int(batch_size), int(n_evals) - done)
        xn = opt.ask(k)
        yn, fn = call(xn)
        opt.tell(xn, yn, fn)
        done += k
    px, py = opt.pareto_front()
    return dict(X=opt._from_unit(np.asarray(opt.x, float)), Y=np.asarray(opt.y, float), failed=~np.asarray(opt.c, bool), pareto_X=px, pareto_Y=py, fail_rate=float(1.0 - np.mean(opt.c)), optimizer=opt)

if __name__ == "__main__":
    import time
    def demo(X):
        f1 = (X[:, 0] - 0.5) ** 2 + (X[:, 1] - 0.5) ** 2
        f2 = (X[:, 0] - 1.5) ** 2 + (X[:, 1] + 0.5) ** 2
        fail = ((X[:, 0] - 0.8) ** 2 + (X[:, 1] - 0.1) ** 2) > 1.2
        Y = np.column_stack([f1, f2]); Y[fail] = np.nan
        return Y, fail
    t0 = time.perf_counter()
    res = optimize(demo, [[-2.0, 3.0], [-2.0, 3.0]], n_evals=80, batch_size=4, seed=0)
    print(f"VIABO OK | N={len(res['Y'])} | pareto={len(res['pareto_Y'])} | fail={res['fail_rate']:.2f} | time={time.perf_counter() - t0:.3f}s")