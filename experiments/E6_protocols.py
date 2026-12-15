"""E6：プロトコル依存。I / II / III の比較、接種比の用量応答、不可逆性、平衡の非一意性。"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np

from common import ROOT, Timer, pmap, save
from dprod import measure as ms
from dprod.models import tier0
from dprod.models.tier0 import K_DIL, MU0, Tier0Model, make_par
from dprod.protocols import Runner

ALPHAS = np.logspace(-3, 1, 13)


def mutual_inhibition(KI=0.15):
    """相互阻害（双安定）：2 員がそれぞれ私有資源で増え、相手を阻害する毒素を出す。"""
    p = make_par(2, 2, 2)
    for i in range(2):
        p["Rin"][i] = 2.0; p["mu0"][i] = MU0; p["ess"][i, i] = 1; p["K"][i, i] = 0.05; p["c"][i, i] = 2.0
        p["produ"][i, i] = K_DIL / 0.995
        p["KI"][i, 1 - i] = KI
    return Tier0Model(p, names=["B", "A"], seed=1.0)


def scenarios():
    """(名前, モデル, 受け手, 相手, 公称 u, 頂点のリスト)。"""
    S = []
    for eps in (0.002, 0.005, 0.01):
        S.append((f"PM1_eps{eps}", tier0.pm1(eps), 0, [1], [0.2, 1.0], [[ub, ua] for ub in (0.0, 0.2, 0.6) for ua in (0.5, 1.0, 8.0)]))
    for Nin in (0.66, 0.70):
        S.append((f"PM2_Nin{Nin}", tier0.pm2(Nin), 0, [1], [0.1, 0.1], [[ub, ua] for ub in (0.0, 0.1, 0.3, 0.5) for ua in (0.0, 0.1, 0.3, 0.5)]))
        S.append((f"PM2prod_Nin{Nin}", tier0.pm2(Nin, liebig=False), 0, [1], [0.1, 0.1], [[ub, ua] for ub in (0.1, 0.5) for ua in (0.1, 0.5)]))
    for mech, kw in (("COMP", {}), ("INHIB", {}), ("KILL", {}), ("FEED", dict(feed=0.02))):
        S.append((f"PM4_{mech}", tier0.pm4(mech, **kw), 0, [1], [0.2, 1.0], [[ub, ua] for ub in (0.0, 0.2, 0.6) for ua in (0.5, 1.0, 2.0)]))
    S.append(("relay", tier0.pm3_relay(), 0, [1, 2], [0.0, 1.0, 1.0], [[0.0, a, c] for a in (0.5, 1.0, 4.0) for c in (0.5, 1.0, 4.0)]))
    S.append(("detox", tier0.pm3_detox(), 0, [1, 2], [0.0, 1.0, 1.0], [[0.0, a, c] for a in (0.5, 1.0, 2.0) for c in (0.5, 1.0, 2.0)]))
    S.append(("detox_A_only", tier0.pm3_detox(), 0, [1], [0.0, 1.0, 1.0], [[0.0, a, 1.0] for a in (0.5, 1.0, 2.0)]))
    S.append(("mutual_inhibition", mutual_inhibition(), 0, [1], [1.0, 1.0], [[1.0, 1.0], [1.0, 2.0], [2.0, 1.0]]))
    return S


def scen_job(k):
    name, m, recv, C, u0, verts = scenarios()[k]
    R = Runner(m, nt=1201)
    rows = []
    u0 = np.array(u0, float)
    for v in verts:
        u = np.array(v, float)
        rI = R.run_I(tuple([recv] + C), u, u0, receivers=(recv,))[recv]
        rII = R.run_II(recv, C, u)
        rIII = R.run_III(recv, C, u)
        rows.append(dict(u=v, D_I=rI["D"], D_II=rII["D"], D_III=rIII["D"], D_irr=rIII["D_irr"], t_recover=rIII["t_recover"],
                         extinct_at_eq=rIII["extinct_at_eq"], eq_converged=rIII["eq_converged"],
                         lev_I={l: x["d"] for l, x in rI["levels"].items()}, lev_II={l: x["d"] for l, x in rII["levels"].items()},
                         pre_I=max(x["pre"] for x in rI["levels"].values()), pre_II=max(x["pre"] for x in rII["levels"].values())))
    return dict(name=name, rows=rows)


def alpha_job(k, u):
    name, m, recv, C, u0, verts = scenarios()[k]
    R = Runner(m, nt=1201)
    out = []
    for a in ALPHAS:
        r = R.run_II(recv, C, np.array(u, float), alpha=float(a))
        out.append(dict(alpha=float(a), D=r["D"], pre=max(x["pre"] for x in r["levels"].values()), tau=r["tau"],
                        levels={l: x["pre"] for l, x in r["levels"].items()}))
    return dict(name=name, u=u, curve=out)


def nonunique_eq():
    """F1：対称ツインが両方とも窒素律速になると平衡は線分（中立安定）。接種比を変えた omega 極限の比較。"""
    out = {}
    for Nin, label in ((0.40, "both_N_limited"), (0.90, "carbon_limited")):
        m = tier0.pm2(Nin)
        res = []
        for a in (0.1, 1.0, 10.0):
            R = Runner(m, max_chunks=40)
            u = np.array([0.1, 0.1])
            y = R.invasion_init(0, [1], u, a)
            y, ok, rate = R._relax(y, u, np.array([1, 1]))
            res.append(dict(alpha=a, N_B=float(y[3]), N_A=float(y[4]), converged=bool(ok), rate=rate))
        out[label] = dict(Nin=Nin, limits=res, spread_NB=float(max(r["N_B"] for r in res) - min(r["N_B"] for r in res)))
    return out


def main():
    tm = Timer()
    S = scenarios()
    rows = pmap(scen_job, list(range(len(S))), batch=1)
    res = dict(scenarios={r["name"]: r["rows"] for r in rows})
    ratio, nI, nII = [], 0, 0
    pts = []
    for r in rows:
        for x in r["rows"]:
            dI = x["D_I"] if np.isfinite(x["D_I"]) else 1e9
            dII = x["D_II"] if np.isfinite(x["D_II"]) else 1e9
            if max(dI, dII) > 1e-6:
                pts.append((r["name"], dI, dII))
    ge = sum(1 for _, a, b in pts if b >= a * (1 - 1e-9))
    res["tier0_library"] = dict(n=len(pts), P_DII_ge_DI=ms.wilson(ge, len(pts)),
                                median_ratio=float(np.median([b / max(a, 1e-300) for _, a, b in pts if a > 1e-9])),
                                exceptions=[(n, a, b) for n, a, b in pts if b < a * (1 - 1e-9)][:40])
    print("tier0 library", res["tier0_library"]["P_DII_ge_DI"], res["tier0_library"]["median_ratio"], tm(), flush=True)
    # 他の実験の結果からも集計（E1 Tier 0 / Tier 1 の格子、E4 の無作為群集）
    ext = {}
    try:
        e1 = json.load(open(os.path.join(ROOT, "results/E1_tier0/summary.json")))
        tot = ok = 0
        for eps in (0.002, 0.005, 0.01):
            a = np.array(e1[f"eps{eps}_I"]["levels"]["all"]["s"], float); b = np.array(e1[f"eps{eps}_II"]["levels"]["all"]["s"], float)
            tot += a.size; ok += int((b >= a).sum())
        ext["E1_tier0_grid"] = ms.wilson(ok, tot)
        e1 = json.load(open(os.path.join(ROOT, "results/E1_tier1/summary.json")))
        tot = ok = 0
        for Nin in ("600", "480", "455"):
            f = lambda x: np.array([[1e9 if v == "inf" else v for v in row] for row in x], float)
            a = f(e1[f"Nin{Nin}_I"]["all"]["s"]); b = f(e1[f"Nin{Nin}_II"]["all"]["s"])
            tot += a.size; ok += int((b >= a).sum())
        ext["E1_tier1_grid"] = ms.wilson(ok, tot)
        for N in (2, 3, 4, 5, 6):
            p = os.path.join(ROOT, f"results/E4/communities_N{N}.json")
            if os.path.exists(p):
                rr = json.load(open(p))["rows"]
                g = lambda v: 1e9 if v == "inf" else v
                a = np.array([g(r["I_full"]["full"]) for r in rr]); b = np.array([g(r["II_full"]["full"]) for r in rr])
                sel = np.maximum(a, b) > 1e-6
                ext[f"E4_random_N{N}"] = ms.wilson(int((b[sel] >= a[sel]).sum()), int(sel.sum()))
    except Exception as e:      # 他の実験が未完了でも E6 本体は出力する
        ext["error"] = repr(e)
    res["DII_ge_DI_other_experiments"] = ext
    print(ext, flush=True)
    # プロトコル III：不可逆性
    irr = {}
    for r in rows:
        vals = [x["D_irr"] for x in r["rows"]]
        irr[r["name"]] = dict(D_irr_max=float(np.max(vals)), any_extinct=bool(any(x["extinct_at_eq"] for x in r["rows"])),
                              t_recover_max=float(np.max([x["t_recover"] for x in r["rows"]])))
    res["irreversibility"] = irr
    print("D_irr", {k: (float('%.3g' % v["D_irr_max"]), v["any_extinct"]) for k, v in irr.items()}, flush=True)
    # 接種比の用量応答
    names = [s[0] for s in S]
    jobs = [(names.index("PM1_eps0.01"), [0.2, 1.0]), (names.index("PM1_eps0.01"), [0.6, 8.0]),
            (names.index("PM2_Nin0.66"), [0.5, 0.2]), (names.index("detox"), [0.0, 1.0, 1.0]),
            (names.index("relay"), [0.0, 1.0, 1.0]), (names.index("PM4_KILL"), [0.2, 1.0]),
            (names.index("mutual_inhibition"), [1.0, 1.0])]
    res["alpha_dose_response"] = pmap(alpha_job, jobs, batch=1)
    for c in res["alpha_dose_response"]:
        print(c["name"], c["u"], [(float('%.2g' % x["alpha"]), float('%.3g' % x["pre"]), x["D"] == np.inf) for x in c["curve"]], flush=True)
    res["nonunique_equilibrium"] = nonunique_eq()
    print(res["nonunique_equilibrium"], flush=True)
    res["runtime_s"] = tm()
    save("E6", res)
    print("done", tm())


if __name__ == "__main__":
    main()
