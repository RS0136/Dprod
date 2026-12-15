"""E1（Tier 0）：積集合マップと契約の前線。PM1、漏れ 3 水準、プロトコル I / II。"""
from __future__ import annotations

import numpy as np

from common import Timer, pmap, save
from dprod import closedform as cf
from dprod import measure as ms
from dprod.models import tier0
from dprod.protocols import Runner
from dprod.search import monotone_test, sup_search

EPS = (0.002, 0.005, 0.01)
UA = 2.0 ** np.linspace(-1, 3, 17)          # 0.5 … 8、公称 1（添字 4）
UB = np.linspace(0.0, 0.6, 16)              # 0 … 0.6、公称 0.2（添字 5）
I0, J0 = 4, 5
U0 = (1.0, 0.2)
LEVELS = ("env", "cell", "pop")


def row(eps, prot, a):
    R = Runner(tier0.pm1(eps), nt=1201)
    g, aux = R.grid_2body(0, 1, UA[a:a + 1], UB, U0, prot)
    return {k: v[0] for k, v in g.items()}, aux["tau"][0]


def point(eps, prot, ua, ub, lev):
    R = Runner(tier0.pm1(eps), nt=601)
    u = np.array([ub, ua])
    r = R.run_I((0, 1), u, np.array([U0[1], U0[0]]), receivers=(0,))[0] if prot == "I" else R.run_II(0, (1,), u)
    if lev == "all":
        return max(v["d"] for k, v in r["levels"].items())
    return r["levels"][lev]["d"]


def lambda_bisect(eps, prot, lev, cap=1.0, nit=14):
    """lambda_1：U(lambda) の頂点と軸端で D(lambda) を評価（単調性の検査を通った場合に厳密）。"""
    def D(lam):
        a = [U0[0] + lam * (UA[0] - U0[0]), U0[0] + lam * (UA[-1] - U0[0])]
        b = [U0[1] + lam * (UB[0] - U0[1]), U0[1] + lam * (UB[-1] - U0[1])]
        pts = [(x, y) for x in a + [U0[0]] for y in b + [U0[1]]]
        return max(point(eps, prot, x, y, lev) for x, y in pts)
    if D(1.0) <= cap:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(nit):
        mid = 0.5 * (lo + hi)
        if D(mid) <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def analyse(eps, prot, G, TAU):
    out = dict(eps=eps, protocol=prot, levels={})
    for lev in LEVELS + ("all",):
        s = np.maximum.reduce([G[l] for l in LEVELS]) if lev == "all" else G[lev]
        f = ms.four_layer(s, I0, J0)
        f["telescoping_ok"] = ms.telescoping_ok(f)
        f["rho1"] = ms.rank1_fraction(s)
        f["anova_log"] = ms.anova_log(s)
        lin = ms.xi_in_box(s, I0, J0, 1.0)
        f["linear_box"] = None if lin is None else {k: lin[k] for k in ("M0", "MA", "MB", "MAB", "xi", "rho1", "box")}
        comp = ms.finite_companions(s, UA, UB, I0, J0)
        f.update(nu1=comp["nu1"], frac_breakdown=comp["frac_breakdown"], lambda1_interp=comp["lambda1"],
                 lambda_inf=comp["lambda_inf"])
        boxes = ms.pareto_boxes(s, I0, J0)
        f["pareto"] = [dict(uA=[UA[a0], UA[a1]], uB=[UB[b0], UB[b1]]) for a0, a1, b0, b1 in boxes]
        f["n_maximal_boxes"] = len(boxes)
        f["s"] = s
        out["levels"][lev] = f
    out["tau"] = TAU
    # 閉形式との重ね描き：静的集団偏差（プロトコル I の終端値）、破綻境界
    stat = np.array([[cf.pm1_static_pop(a, b, eps) for b in UB] for a in UA])
    zT = np.abs(G["zT_pop"])
    out["closedform_static_pop"] = stat
    out["static_pop_relerr_max"] = float(np.max(np.abs(zT - stat) / stat))
    out["uc_of_uB"] = [cf.pm1_uc(b, eps) for b in UB]
    return out


def main():
    tm = Timer()
    res = {}
    for eps in EPS:
        for prot in ("I", "II"):
            rows = pmap(row, [(eps, prot, a) for a in range(len(UA))])
            G = {k: np.stack([r[0][k] for r in rows]) for k in rows[0][0]}
            TAU = np.stack([r[1] for r in rows])
            res[f"eps{eps}_{prot}"] = analyse(eps, prot, G, TAU)
            print(eps, prot, {l: {k: round(float(res[f'eps{eps}_{prot}']['levels'][l][k]), 4) for k in ('M0', 'MA', 'MB', 'MAB', 'D_x', 'xi', 'rho1')} for l in LEVELS}, tm(), flush=True)
    # 単調性の検査（無作為線分 200 本）と内部探索、lambda_1 の二分法（eps=0.002）
    eps = 0.002
    extra = {}
    for prot in ("I", "II"):
        for lev in LEVELS:
            fun = lambda x, prot=prot, lev=lev: point(eps, prot, x[0], x[1], lev)
            sr = sup_search(fun, [(UA[0], UA[-1]), (UB[0], UB[-1])], nominal=U0, nseg=200, seed=1)
            sr["grid_MAB"] = float(res[f"eps{eps}_{prot}"]["levels"][lev]["MAB"])
            sr["lambda1_bisect"] = lambda_bisect(eps, prot, lev)
            extra[f"{prot}_{lev}"] = sr
            print("search", prot, lev, sr, tm(), flush=True)
    res["search_eps0.002"] = extra
    # 許容幅を公称点の値で固定した場合（A2）：環境階層の M_AB
    R = Runner(tier0.pm1(0.002), nt=1201)
    tol_fixed, _ = R.tol(0, U0[1])
    worst = 0.0
    for ua in (UA[0], UA[-1]):
        for ub in (UB[0], UB[-1]):
            u = np.array([ub, ua])
            Y = R.run_I((0, 1), u, np.array([U0[1], U0[0]]), receivers=(0,), keep=True)
            r = R.score(0, Y["traj"][:, 0], Y["U"][0], Y["MASK"][0], Y["traj"][:, 1], ub, tol=tol_fixed)
            worst = max(worst, r["levels"]["env"]["d"])
    res["env_MAB_fixed_nominal_tolerance"] = worst
    res["grid"] = dict(uA=UA, uB=UB, nominal=U0)
    res["runtime_s"] = tm()
    save("E1_tier0", res)
    print("done", tm())


if __name__ == "__main__":
    main()
