"""E1（Tier 1）：鏡像ツインの積集合マップと契約の前線。供給比 3 水準、プロトコル I / II。"""
from __future__ import annotations

import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.protocols import PHYS, Runner

NIN = (600.0, 480.0, 455.0)
UG = np.round(np.linspace(0.0, 0.6, 13), 10)   # 公称 0.2 = 添字 4
I0 = 4
U0 = (0.2, 0.2)
LEVELS = ("env", "info", "met", "reg", "cell", "pop")
RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)


def row(Nin, prot, a, liebig=True):
    R = Runner(ha.twin(Nin=Nin, liebig=liebig), **RK)
    g, aux = R.grid_2body(0, 1, UG[a:a + 1], UG, U0, prot)
    return {k: v[0] for k, v in g.items()}, aux["tau"][0]


def analyse(G):
    out = {}
    G = dict(G)
    G["phys"] = np.maximum.reduce([G[l] for l in PHYS])
    G["all"] = np.maximum(G["phys"], G["env"])
    for lev in LEVELS + ("phys", "all"):
        s = G[lev]
        f = ms.four_layer(s, I0, I0)
        f["rho1"] = ms.rank1_fraction(s)
        lin = ms.xi_in_box(s, I0, I0, 1.0)
        f["linear_box"] = None if lin is None else {k: lin[k] for k in ("M0", "MA", "MB", "MAB", "xi", "rho1", "box")}
        comp = ms.finite_companions(s, UG, UG, I0, I0)
        f.update(nu1=comp["nu1"], frac_breakdown=comp["frac_breakdown"], lambda1_interp=comp["lambda1"])
        boxes = ms.pareto_boxes(s, I0, I0)
        f["pareto"] = [dict(uA=[UG[a0], UG[a1]], uB=[UG[b0], UG[b1]]) for a0, a1, b0, b1 in boxes]
        f["n_maximal_boxes"] = len(boxes)
        f["ofat_max"] = float(max(s[:, I0].max(), s[I0, :].max()))
        f["s"] = s
        out[lev] = f
    return out


def symmetry_check():
    """V3：対称ツインの転置対称 D(A->B)(uA,uB) = D(B->A)(uB,uA)。"""
    R = Runner(ha.twin(Nin=480.0), **RK)
    worst = 0.0
    for ua, ub in ((0.1, 0.5), (0.6, 0.3), (0.45, 0.6)):
        r1 = R.run_II(0, (1,), np.array([ub, ua]))
        r2 = R.run_II(1, (0,), np.array([ua, ub]))
        for l in r1["levels"]:
            d1, d2 = r1["levels"][l]["d"], r2["levels"][l]["d"]
            worst = max(worst, abs(d1 - d2) / max(1e-12, abs(d1), abs(d2)) if max(d1, d2) > 1e-6 else abs(d1 - d2))
    return worst


def main():
    tm = Timer()
    res = {}
    jobs = [(Nin, prot, a) for Nin in NIN for prot in ("I", "II") for a in range(len(UG))]
    rows = pmap(row, jobs, batch=1)
    k = 0
    for Nin in NIN:
        for prot in ("I", "II"):
            rr = rows[k:k + len(UG)]; k += len(UG)
            G = {key: np.stack([r[0][key] for r in rr]) for key in rr[0][0]}
            a = analyse(G)
            a["tau"] = np.stack([r[1] for r in rr])
            res[f"Nin{Nin:g}_{prot}"] = a
            print(Nin, prot, {l: {q: float('%.3g' % a[l][q]) for q in ('M0', 'MA', 'MB', 'MAB', 'D_x')} for l in ("env", "phys", "cell", "pop")},
                  "nbox(phys)", a["phys"]["n_maximal_boxes"], tm(), flush=True)
    res["symmetry_max_rel_diff"] = symmetry_check()
    res["grid"] = dict(u=UG, nominal=U0)
    res["runtime_s"] = tm()
    save("E1_tier1", res)
    print("sym", res["symmetry_max_rel_diff"], "done", tm())


if __name__ == "__main__":
    main()
