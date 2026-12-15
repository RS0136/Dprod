"""上限の探索：頂点と軸 → 単調性の検査 → 内部探索（差分進化）。"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import differential_evolution


def vertices(bounds):
    return [np.array(v) for v in itertools.product(*bounds)]


def monotone_test(fun, bounds, nseg=200, npt=5, seed=0, tol=1e-9):
    """無作為な座標軸平行線分 nseg 本の上で、スコアの増減が変わらないか（命題 3a の前提）。

    座標ごとの単調性を調べるので、線分は 1 座標だけを動かす。戻り値 (全線分で単調か, 違反数, 評価数)。"""
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    d = len(bounds)
    viol = 0
    nev = 0
    signs = {}
    for s in range(nseg):
        x = lo + rng.random(d) * (hi - lo)
        ax = int(rng.integers(d))
        ts = np.sort(lo[ax] + rng.random(npt) * (hi[ax] - lo[ax]))
        vals = []
        for tv in ts:
            xx = x.copy(); xx[ax] = tv
            vals.append(fun(xx)); nev += 1
        dv = np.diff(np.where(np.isfinite(vals), vals, 1e9))
        up = (dv > tol).any(); dn = (dv < -tol).any()
        if up and dn:
            viol += 1
        elif up or dn:
            sg = 1 if up else -1
            signs.setdefault(ax, set()).add(sg)
    mixed = sum(1 for a, sset in signs.items() if len(sset) > 1)
    return (viol == 0 and mixed == 0), viol + mixed, nev


def sup_search(fun, bounds, nominal=None, nseg=200, de_maxiter=15, de_pop=8, seed=0, force_de=False):
    """sup_{u in box} fun(u) の下界。戻り値 dict(value, argmax, method, n_eval, monotone)。"""
    cache = {}

    def f(x):
        key = tuple(np.round(np.asarray(x, float), 12))
        if key not in cache:
            cache[key] = float(fun(np.asarray(x, float)))
        return cache[key]

    pts = vertices(bounds)
    if nominal is not None:
        nominal = np.asarray(nominal, float)
        pts.append(nominal)
        for ax, b in enumerate(bounds):   # 軸（OFAT 層）の端点
            for v in b:
                x = nominal.copy(); x[ax] = v; pts.append(x)
    vals = [f(x) for x in pts]
    best = int(np.argmax(vals))
    out = dict(value=vals[best], argmax=pts[best].tolist(), method="vertex")
    mono, nviol, nev = monotone_test(f, bounds, nseg=nseg, seed=seed)
    out["monotone"] = bool(mono); out["n_violations"] = int(nviol)
    if (not mono or force_de) and np.isfinite(out["value"]):
        res = differential_evolution(lambda x: -min(f(x), 1e9), bounds, maxiter=de_maxiter, popsize=de_pop,
                                     seed=seed, tol=1e-3, polish=False, init="sobol")
        if -res.fun > out["value"] * (1 + 1e-9):
            out.update(value=float(-res.fun), argmax=res.x.tolist(), method="differential_evolution")
    out["n_eval"] = len(cache)
    return out
