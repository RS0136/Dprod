"""Catalytic enzyme-proportional nitrogen sink (proportional to enzyme abundance p,
calibrated to identical steady-state stoichiometry nx*k*p* == Jp*) versus the default
translation-coupled sink (proportional to Jp = gamma*cp) in the Tier 1 host-aware twin.

Outputs: results/R/catalytic_twin.json
"""
from __future__ import annotations

import warnings
import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.protocols import PHYS, Runner

RK_FINE = dict(nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
UG13 = np.round(np.linspace(0.0, 0.6, 13), 10)
I0_13 = 4
U0 = np.array([0.2, 0.2])


def _obs(R, r):
    tau = r["tau"]
    sel = R.t < tau if np.isfinite(tau) else slice(None)
    out = {}
    for lev, v in r["levels"].items():
        z = np.abs(v["z"][sel])
        for k, nm in enumerate(v["names"]):
            out[f"{lev}:{nm}"] = float(z[:, k].max()) if z.size else 0.0
    return out


def _cat_row(Nin, liebig, prot, a):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0, catN=True)
    m.protect_p = True
    R = Runner(m, **RK_FINE)
    out = []
    for ub in UG13:
        u = np.array([ub, UG13[a]])
        if prot == "I":
            r = R.run_I((0, 1), u, U0, receivers=(0,), keep=True)[0]
            conv = bool(r["eq_converged"])
        else:
            r = R.run_II(0, (1,), u, keep=True)
            conv = None
        out.append(dict(obs=_obs(R, r), tau=r["tau"], conv=conv,
                        alone_ok=bool(R.alone_ok(0, ub) and R.alone_ok(1, UG13[a]))))
    return out


def _dt_job(Nin, liebig, prot, ua, ub):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0, catN=True)
    m.protect_p = True
    R = Runner(m, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
    row = dict(Nin=Nin, rule="liebig" if liebig else "product", protocol=prot, uA=ua, uB=ub, by_dt={})
    for dt in (10.0, 2.0, 1.0, 0.25, 0.05):
        t = np.linspace(0.0, 6000.0, int(round(6000.0 / dt)) + 1)
        if prot == "I":
            r = R.run_I((0, 1), np.array([ub, ua]), U0, receivers=(0,), keep=True, t=t)[0]
        else:
            r = R.run_II(0, (1,), np.array([ub, ua]), keep=True, t=t)
        lam = float(np.abs(r["levels"]["cell"]["z"][:, 0]).max())
        p_out = float(np.abs(r["levels"]["cell"]["z"][:, 1]).max()) if ub > 0 else 0.0
        pop = float(np.abs(r["levels"]["pop"]["z"][:, 0]).max())
        met = float(np.abs(r["levels"]["met"]["z"][:, 0]).max())
        row["by_dt"][str(dt)] = dict(lam=lam, p=p_out, pop=pop, met=met, D_phys=r["D_phys"])
    return row


def _ss_equivalence():
    m_jp = ha.twin(Nin=1000.0, liebig=True, sigN=3.0, catN=False)
    m_p = ha.twin(Nin=1000.0, liebig=True, sigN=3.0, catN=True)
    R_jp = Runner(m_jp, nt=601, rtol=1e-10, atol=1e-13, max_chunks=12)
    R_p = Runner(m_p, nt=601, rtol=1e-10, atol=1e-13, max_chunks=12)
    rows = []
    for u in (0.0, 0.2, 0.4, 0.6):
        y1 = R_jp.alone_ss(0, u)
        y2 = R_p.alone_ss(0, u)
        b = m_jp.npool
        c1 = y1[b + 2:b + ha.NC]; c2 = y2[b + 2:b + ha.NC]
        o1 = np.empty(9); o2 = np.empty(9)
        ha._cell(c1, y1[0], 1.0, 1.0, 0.0, 0.0, 0.0, m_jp.par, 0, u * 100.0, o1)
        ha._cell(c2, y2[0], 1.0, 1.0, 0.0, 0.0, 0.0, m_p.par, 0, u * 100.0, o2)
        d_jp = float(m_jp.par.nn * (o1[2] + 3.0 * o1[4]) * y1[b])
        d_p = float(m_p.par.nn * (o2[2] + 3.0 * ha.nx * m_p.par.k * c2[6]) * y2[b])
        rel = abs(d_jp - d_p) / max(d_jp, 1e-30)
        rows.append(dict(u=u, demand_Jp=d_jp, demand_p=d_p, rel_diff=rel))
    return rows


def main():
    tm = Timer()
    ss = _ss_equivalence()
    print("=== Steady-state equivalence (Jp vs p sink) ===", flush=True)
    for r in ss:
        print(f"  u={r['u']}: d_Jp={r['demand_Jp']:.8f} d_p={r['demand_p']:.8f} rel={r['rel_diff']:.2e}", flush=True)

    cfgs = [
        (480.0, True, "I"),
        (480.0, True, "II"),
        (480.0, False, "I"),
        (480.0, False, "II"),
        (490.0, True, "II"),
        (490.0, False, "II"),
    ]
    rows = pmap(_cat_row, [(c[0], c[1], c[2], a) for c in cfgs for a in range(len(UG13))], batch=1)
    res = {"ss_equivalence": ss, "grid": dict(u=UG13, nominal=U0)}
    k = 0
    for Nin, lb, prot in cfgs:
        rr = rows[k:k + len(UG13)]; k += len(UG13)
        keys = list(rr[0][0]["obs"].keys())
        d = dict(Nin=Nin, rule="liebig" if lb else "product", protocol=prot, dt=0.25, nt=24001, catN=True, obs={})
        G = {key: np.array([[rr[a][b]["obs"][key] for b in range(len(UG13))] for a in range(len(UG13))]) for key in keys}
        if "cell:p" in G:
            G["cell:p"][:, 0] = 0.0
        G["internal"] = np.maximum.reduce([G[key] for key in keys if key.split(":")[0] in ("info", "met", "reg")])
        G["external"] = np.maximum.reduce([G["cell:lam"], G["pop:n"], G["cell:p"]])
        for key, s in G.items():
            f = ms.four_layer(s, I0_13, I0_13)
            ia, ib = np.unravel_index(int(np.argmax(s)), s.shape)
            d["obs"][key] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"],
                                 argmax=[float(UG13[ia]), float(UG13[ib])],
                                 n_gt1=int((s > 1).sum()),
                                 interior=bool(0 < ia < len(UG13) - 1 or 0 < ib < len(UG13) - 1))
        d["n_breakdown"] = int(sum(np.isfinite(rr[a][b]["tau"]) for a in range(len(UG13)) for b in range(len(UG13))))
        d["n_eq_unconverged"] = None if prot == "II" else int(sum(not rr[a][b]["conv"] for a in range(len(UG13)) for b in range(len(UG13))))
        d["n_alone_unconverged"] = int(sum(not rr[a][b]["alone_ok"] for a in range(len(UG13)) for b in range(len(UG13))))
        d["pareto"] = {key: [dict(uA=[UG13[a0], UG13[a1]], uB=[UG13[b0], UG13[b1]])
                             for a0, a1, b0, b1 in ms.pareto_boxes(G[key], I0_13, I0_13)]
                       for key in ("cell:lam", "cell:p", "internal", "external")}
        res[f"Nin{Nin:g}_{d['rule']}_{prot}"] = d
        print(f"catN Nin={Nin:g} {d['rule']:7s} P{prot}:",
              {key: [float("%.3g" % d["obs"][key][q]) for q in ("M0", "MA", "MB", "MAB")]
               for key in ("cell:lam", "pop:n", "cell:p", "internal")},
              "nbox(lam,int)=", (len(d["pareto"]["cell:lam"]), len(d["pareto"]["internal"])),
              "argmax_lam=", d["obs"]["cell:lam"]["argmax"], flush=True)

    # Also test sigN=2 midpoint (420.59) with catN=True
    mid2 = {}
    for lab, lb in (("sigN2_mid_liebig_I", True), ("sigN2_mid_product_I", False)):
        mm = ha.twin(Nin=420.59, liebig=lb, sigN=2.0, catN=True); mm.protect_p = True
        R = Runner(mm, **RK_FINE)
        pts_d = {}
        for pn, (ua, ub) in (("nom", (0.2, 0.2)), ("A", (0.6, 0.2)), ("B", (0.2, 0.6)), ("AB", (0.6, 0.6))):
            r = R.run_I((0, 1), np.array([ub, ua]), U0, receivers=(0,), keep=True)[0]
            ob = _obs(R, r)
            pts_d[pn] = dict(lam=ob["cell:lam"], p=ob["cell:p"], pop=ob["pop:n"],
                             internal=max(ob[k] for k in ob if k.split(":")[0] in ("info", "met", "reg")))
        mid2[lab] = pts_d
        print(f"{lab}: A(lam={pts_d['A']['lam']:.3g},p={pts_d['A']['p']:.3g},int={pts_d['A']['internal']:.3g})"
              f" B(lam={pts_d['B']['lam']:.3g},p={pts_d['B']['p']:.3g},int={pts_d['B']['internal']:.3g})"
              f" -> AB(lam={pts_d['AB']['lam']:.3g},p={pts_d['AB']['p']:.3g},int={pts_d['AB']['internal']:.3g})", flush=True)
    res["sigN2_midpoint"] = mid2

    cjobs = [
        (480.0, True, "I", 0.6, 0.6),
        (480.0, True, "II", 0.6, 0.2),
        (480.0, True, "II", 0.6, 0.6),
        (490.0, True, "II", 0.6, 0.2),
        (490.0, True, "II", 0.6, 0.6),
        (490.0, False, "II", 0.6, 0.6),
    ]
    res["dt_convergence"] = pmap(_dt_job, cjobs, batch=1)
    print("=== Catalytic dt audit ===", flush=True)
    for r in res["dt_convergence"]:
        s = ", ".join(f"dt={dt}:{v['lam']:.4g}" for dt, v in r["by_dt"].items())
        print(f"  Nin={r['Nin']} {r['rule']:7s} P{r['protocol']} ({r['uA']},{r['uB']}): {s}", flush=True)

    res["runtime_s"] = tm()
    save("catalytic_twin", res, sub="R")
    print(f"Done in {res['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
