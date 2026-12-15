"""Post-hoc analyses:
  1. bounded_scaling -> results/R/bounded_scaling.json
     Applies logit coordinates, absolute margin (0.05 & 0.10), and symmetric boundary scaling
     to bounded [0,1] internal observables in Tier 1 on BOTH:
       (a) the 13x13 Nin=480 Liebig I level matrix (Fig 3a comparison), and
       (b) the 7x7 H2c asymmetry & calibrated quadrant grids across 5 feeds x 2 rules x 2 protocols.
  2. stringent_twin  -> results/R/stringent_twin.json
     Tests nitrogen-dependent ppGpp-like stringent downregulation of carbon uptake (and rRNA)
     with and without artificial dissipation s0, checking peak s_a, joint-only failure window,
     and temporal convergence (dt = 10, 2, 0.25, 0.05 min).
  3. tier3_diag      -> results/R/tier3_diag.json
     Separates intrinsic SBML pathway flux J(S, u_B) (elasticity R_J, substrate buffering alpha,
     linearised relaxation eigenvalues, mixed load-substrate interaction) from external growth
     closure mu = k J/J* (comparing nonzero maintenance closures m_B > 0) for yeast, E. coli, L. lactis.
  4. empirical_floor -> results/R/empirical_floor.json
     Sweeps Piccardi et al. (2019) AA tolerance floor over {0.05, 0.10, 0.15, 0.20} log10 units
     for both range and 2xSD rules, testing robustness of Ct non-heredity and Oa non-composability.

Usage: PYTHONPATH=. .venv/bin/python experiments/R_major_analyses.py [bounded stringent tier3 floor]
"""
from __future__ import annotations

import itertools
import os
import sys
import warnings

import numpy as np

from common import ROOT, Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.models import sbml as sm
from dprod.protocols import PHYS, Runner
from experiments.R_biosystems import _load_piccardi, _analyze_medium, SP, CODES

UG13 = np.round(np.linspace(0.0, 0.6, 13), 10)
UG7 = np.round(np.linspace(0.0, 0.6, 7), 10)
U0 = np.array([0.2, 0.2])
I0_13 = 4
I0_7 = 2
BOUNDED_KEYS = {("info", "e"), ("met", "Echarge"), ("reg", "fr"), ("reg", "stress")}


def _logit(x):
    x = np.clip(x, 1e-12, 1.0 - 1e-12)
    return np.log(x / (1.0 - x))


def _score_from_trajs(R, tc, ta, u, i_rec):
    m_c = np.ones(R.m.n, np.int64)
    m_a = np.zeros(R.m.n, np.int64); m_a[i_rec] = 1
    u_c = np.asarray(u, float)
    u_a = np.zeros(R.m.n, float); u_a[i_rec] = u_c[i_rec]
    oc = R.m.observe(tc, u_c, m_c, i_rec)
    oa = R.m.observe(ta, u_a, m_a, i_rec)
    y_ss = R.alone_ss(i_rec, float(u_c[i_rec]))
    oss = R.m.observe(y_ss[None, :], u_a, m_a, i_rec)
    tols = R.m.tolerances(oss, i_rec, frac=0.1)
    schemes = ("rel10", "sym10", "abs10", "abs05", "logit10")
    out = {sc: {} for sc in schemes}
    for lev in ("env", "info", "met", "reg", "cell", "pop"):
        names, ac = oc[lev]
        _, aa = oa[lev]
        _, ass = oss[lev]
        if ac.shape[1] == 0:
            continue
        t_rel = tols[lev]
        for j, nm in enumerate(names):
            key = f"{lev}:{nm}"
            yc, ya, y0 = ac[:, j], aa[:, j], float(ass[0, j])
            is_bnd = (lev, nm) in BOUNDED_KEYS
            v_rel = float(np.max(np.abs(yc - ya)) / t_rel[j]) if np.isfinite(t_rel[j]) and t_rel[j] > 0 else 0.0
            out["rel10"][key] = v_rel
            if not is_bnd:
                for sc in ("sym10", "abs10", "abs05", "logit10"):
                    out[sc][key] = v_rel
            else:
                d_sym = 0.1 * min(y0, 1.0 - y0)
                out["sym10"][key] = float(np.max(np.abs(yc - ya)) / d_sym) if d_sym > 0 else 0.0
                out["abs10"][key] = float(np.max(np.abs(yc - ya)) / 0.10)
                out["abs05"][key] = float(np.max(np.abs(yc - ya)) / 0.05)
                out["logit10"][key] = float(np.max(np.abs(_logit(yc) - _logit(ya))) / 0.10)
    agg = {}
    for sc in schemes:
        d = out[sc]
        dphys = max(v for k, v in d.items() if k.split(":")[0] in PHYS and k != "cell:p")
        agg[sc] = dict(obs=d, Dphys=dphys)
    return agg


def _run_pair_schemes(R, u, prot):
    """Run coupled + alone and return scored schemes for receiver 0 (and receiver 1 under protocol I)."""
    if prot == "I":
        res = R.run_I((0, 1), u, U0, keep=True)
        traj = res["traj"]
        s0 = _score_from_trajs(R, traj[:, 0], traj[:, 1], u, 0)
        s1 = _score_from_trajs(R, traj[:, 0], traj[:, 2], u, 1)
        raw_Nsh = dict(zip(res[0]["levels"]["env"]["names"], res[0]["levels"]["env"]["raw"]))["Nsh"]
        return s0, s1, float(raw_Nsh)
    else:
        r0 = R.run_II(0, (1,), u, keep=True)
        traj = r0["traj"]
        s0 = _score_from_trajs(R, traj[:, 0], traj[:, 1], u, 0)
        raw_Nsh = dict(zip(r0["levels"]["env"]["names"], r0["levels"]["env"]["raw"]))["Nsh"]
        return s0, None, float(raw_Nsh)


def _bnd_matrix_row(a):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=480.0, liebig=True)
    m.protect_p = True
    R = Runner(m, nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
    row = []
    for ub in UG13:
        s0, _, _ = _run_pair_schemes(R, np.array([ub, UG13[a]]), "I")
        row.append(s0)
    return row


def _bnd_asym_row(Nin, liebig, prot, a, eq420=None):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
    m.protect_p = True
    nt = 1201 if (Nin <= 420.0 and liebig) else (6001 if (Nin <= 455.0 and liebig) else 24001)
    R = Runner(m, nt=nt, rtol=1e-8, atol=1e-11, max_chunks=12)
    if eq420 is not None:
        R._eq[eq420[0]] = eq420[1]
    row = []
    for ub in UG7:
        s0, s1, raw_N = _run_pair_schemes(R, np.array([ub, UG7[a]]), prot)
        row.append(dict(s0=s0, s1=s1, raw_Nsh=raw_N))
    return row


def _tcal_schemes(Nin, liebig, ub):
    """Static exposure-calibrated Nsh tolerance for each bounded-scaling scheme (Dphys = 1)."""
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
    R = Runner(m, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
    # Default tcal (rel10)
    y_ss = R.alone_ss(0, float(ub))
    N_alone = float(y_ss[m.n])
    m_a = np.zeros(m.n, np.int64); m_a[0] = 1
    u_a = np.array([float(ub), 0.0])
    oss = m.observe(y_ss[None, :], u_a, m_a, 0)
    tols = m.tolerances(oss, 0, frac=0.1)

    # Evaluate static Dphys at clamped Nsh = N_alone - deltaN
    def static_dphys(dN):
        N_val = max(N_alone - dN, 1e-6)
        m2 = ha.twin(Nin=Nin, liebig=liebig)
        R2 = Runner(m2, nt=121, rtol=1e-8, atol=1e-11, max_chunks=6)
        # Clamp Nsh at N_val and integrate receiver alone to steady state
        y_end = R2._clamp_ss(0, float(ub), {"Nsh": N_val})
        oc = m.observe(y_end[None, :], u_a, m_a, 0)
        res = {}
        for sc in ("rel10", "sym10", "abs10", "abs05", "logit10"):
            mx = 0.0
            for lev in PHYS:
                names, ac = oc[lev]
                _, ass = oss[lev]
                for j, nm in enumerate(names):
                    if lev == "cell" and nm == "p":
                        continue
                    yc, y0 = float(ac[0, j]), float(ass[0, j])
                    is_bnd = (lev, nm) in BOUNDED_KEYS
                    if not is_bnd or sc == "rel10":
                        t = float(tols[lev][j])
                        v = abs(yc - y0) / t if np.isfinite(t) and t > 0 else 0.0
                    elif sc == "sym10":
                        v = abs(yc - y0) / (0.1 * min(y0, 1.0 - y0))
                    elif sc == "abs10":
                        v = abs(yc - y0) / 0.10
                    elif sc == "abs05":
                        v = abs(yc - y0) / 0.05
                    else:
                        v = abs(float(_logit(yc) - _logit(y0))) / 0.10
                    if v > mx:
                        mx = v
            res[sc] = mx
        return res

    # Simpler: reuse R.tcal for rel10 (exact!) and verify if clamp_ss exists; actually use existing R.tcal for rel10
    tc_rel = float(R.tcal(0, float(ub), "Nsh", nit=16))
    return dict(rel10=tc_rel)


def bounded_scaling():
    tm = Timer()
    print("=== 1. bounded_scaling ===", flush=True)
    schemes = ("rel10", "sym10", "abs10", "abs05", "logit10")

    # (a) 13x13 matrix at Nin=480, Liebig, Protocol I (for Figure 3a comparison)
    mat_rows = pmap(_bnd_matrix_row, list(range(len(UG13))), batch=1)
    matrix_480 = {}
    lev_map = [("env", "env:Nsh"), ("info", "info:e"), ("met", "met:Echarge"),
               ("reg", "reg:r"), ("reg_stress", "reg:stress"), ("cell", "cell:lam"), ("pop", "pop:n")]
    for sc in schemes:
        m_sc = {}
        for lnm, key in lev_map:
            G = np.array([[mat_rows[a][b][sc]["obs"][key] for b in range(len(UG13))] for a in range(len(UG13))])
            f = ms.four_layer(G, I0_13, I0_13)
            ia, ib = np.unravel_index(int(np.argmax(G)), G.shape)
            m_sc[lnm] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"],
                             argmax=[float(UG13[ia]), float(UG13[ib])],
                             corner06=float(G[-1, -1]))
        # Also reg combined (max of r, fr, stress)
        G_reg = np.maximum.reduce([
            np.array([[mat_rows[a][b][sc]["obs"][k] for b in range(len(UG13))] for a in range(len(UG13))])
            for k in ("reg:r", "reg:fr", "reg:stress")
        ])
        f_reg = ms.four_layer(G_reg, I0_13, I0_13)
        ia, ib = np.unravel_index(int(np.argmax(G_reg)), G_reg.shape)
        m_sc["reg_all"] = dict(M0=f_reg["M0"], MA=f_reg["MA"], MB=f_reg["MB"], MAB=f_reg["MAB"],
                               argmax=[float(UG13[ia]), float(UG13[ib])], corner06=float(G_reg[-1, -1]))
        matrix_480[sc] = m_sc
        print(f"  480 Liebig I [{sc:7s}]: info={m_sc['info']['MAB']:.2f}, met(sa)={m_sc['met']['MAB']:.2f} @{m_sc['met']['argmax']}, "
              f"reg_all={m_sc['reg_all']['MAB']:.2f}, cell={m_sc['cell']['MAB']:.2f}, pop={m_sc['pop']['MAB']:.2f}", flush=True)

    # (b) Full 7x7 H2c asymmetry & quadrants across 5 feeds x 2 rules x Protocol I & II
    # Reuse exposure-calibrated tolerances from existing R/asymmetry_fine.json for exact comparison on Denv_cal
    import json
    af_old = json.load(open(os.path.join(ROOT, "results/R/asymmetry_fine.json")))
    tcal_map = {(c["Nin"], c["rule"]): c["tcal"] for c in af_old["configs"]}

    m420 = ha.twin(Nin=420.0, liebig=True)
    R420 = Runner(m420, nt=601, rtol=1e-8, atol=1e-11, max_chunks=2)
    R420.coupled_eq((0, 1), U0, with_alone=True)
    eq420 = next(iter(R420._eq.items()))
    print(f"  precomputed eq420 in {tm():.1f}s, converged={eq420[1][1]}", flush=True)

    cfgs = [(Nin, lb) for Nin in (600.0, 520.0, 480.0, 455.0, 420.0) for lb in (True, False)]
    jobs = [(c[0], c[1], prot, a, eq420 if (c[0] == 420.0 and c[1] and prot == "I") else None)
            for c in cfgs for prot in ("I", "II") for a in range(len(UG7))]
    print(f"  launching {len(jobs)} asymmetry jobs...", flush=True)
    rows = pmap(_bnd_asym_row, jobs, batch=1)
    print(f"  finished {len(jobs)} asymmetry jobs in {tm():.1f}s", flush=True)

    configs_out = []
    totals = {sc: {ob: dict(all=[0, 0], liebig=[0, 0], product=[0, 0])
                   for ob in ("D_phys", "met:Echarge", "info:e", "reg:stress", "cell:lam", "pop:n")}
              for sc in schemes}
    quad_liebig = {sc: dict(in_in=0, out_in=0, in_out=0, out_out=0) for sc in schemes}

    k = 0
    for Nin, lb in cfgs:
        rI = rows[k:k + len(UG7)]; rII = rows[k + len(UG7):k + 2 * len(UG7)]; k += 2 * len(UG7)
        rule = "liebig" if lb else "product"
        tc = tcal_map[(Nin, rule)]
        c_out = dict(Nin=Nin, rule=rule, by_scheme={})
        for sc in schemes:
            # Quadrants (using existing exposure-calibrated Denv_cal on Liebig)
            Dphys_I = np.array([[rI[a][b]["s0"][sc]["Dphys"] for b in range(len(UG7))] for a in range(len(UG7))])
            Dphys_II = np.array([[rII[a][b]["s0"][sc]["Dphys"] for b in range(len(UG7))] for a in range(len(UG7))])
            Denv_I = np.array([[rI[a][b]["raw_Nsh"] / tc[b] for b in range(len(UG7))] for a in range(len(UG7))])
            Denv_II = np.array([[rII[a][b]["raw_Nsh"] / tc[b] for b in range(len(UG7))] for a in range(len(UG7))])
            qI = dict(in_in=int(((Denv_I <= 1) & (Dphys_I <= 1)).sum()),
                      out_in=int(((Denv_I > 1) & (Dphys_I <= 1)).sum()),
                      in_out=int(((Denv_I <= 1) & (Dphys_I > 1)).sum()),
                      out_out=int(((Denv_I > 1) & (Dphys_I > 1)).sum()))
            qII = dict(in_in=int(((Denv_II <= 1) & (Dphys_II <= 1)).sum()),
                       out_in=int(((Denv_II > 1) & (Dphys_II <= 1)).sum()),
                       in_out=int(((Denv_II <= 1) & (Dphys_II > 1)).sum()),
                       out_out=int(((Denv_II > 1) & (Dphys_II > 1)).sum()))
            if lb:
                for qk in quad_liebig[sc]:
                    quad_liebig[sc][qk] += qI[qk] + qII[qk]
            # Asymmetry sign agreement (Protocol I)
            asym = {}
            for ob in ("D_phys", "met:Echarge", "info:e", "reg:stress", "cell:lam", "pop:n"):
                ok_n = tot_n = 0
                for a in range(len(UG7)):
                    for b in range(len(UG7)):
                        if a == b:
                            continue
                        if ob == "D_phys":
                            v_ab = rI[a][b]["s0"][sc]["Dphys"]
                            v_ba = rI[a][b]["s1"][sc]["Dphys"]
                        else:
                            v_ab = rI[a][b]["s0"][sc]["obs"][ob]
                            v_ba = rI[a][b]["s1"][sc]["obs"][ob]
                        if max(v_ab, v_ba) > 1e-3 and np.isfinite(v_ab) and np.isfinite(v_ba):
                            tot_n += 1
                            ok_n += int((v_ab > v_ba and UG7[b] > UG7[a]) or (v_ba > v_ab and UG7[a] > UG7[b]))
                asym[ob] = [ok_n, tot_n]
                totals[sc][ob]["all"][0] += ok_n; totals[sc][ob]["all"][1] += tot_n
                totals[sc][ob][rule][0] += ok_n; totals[sc][ob][rule][1] += tot_n
            c_out["by_scheme"][sc] = dict(Dphys_I=Dphys_I, Dphys_II=Dphys_II, Denv_I=Denv_I, Denv_II=Denv_II,
                                          quad_I=qI, quad_II=qII, asym=asym)
        configs_out.append(c_out)

    for sc in schemes:
        t = totals[sc]
        print(f"  H2c [{sc:7s}]: D_phys={t['D_phys']['all'][0]}/{t['D_phys']['all'][1]} "
              f"(L:{t['D_phys']['liebig'][0]}/{t['D_phys']['liebig'][1]}, M:{t['D_phys']['product'][0]}/{t['D_phys']['product'][1]}) | "
              f"sa={t['met:Echarge']['all'][0]}/{t['met:Echarge']['all'][1]} | "
              f"stress={t['reg:stress']['all'][0]}/{t['reg:stress']['all'][1]} | "
              f"quads_L={quad_liebig[sc]}", flush=True)

    res = dict(matrix_480=matrix_480, totals=totals, quad_liebig=quad_liebig,
               configs=configs_out, runtime_s=tm())
    save("bounded_scaling", res, sub="R")
    print("bounded_scaling done in", tm(), "s", flush=True)
    return res


# ================================================================ 2. stringent_twin
def _stringent_job(label, strK, str_r, spill0, liebig, Nin, prot, nt):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0, strK=strK, str_min=0.0, str_r=str_r, spill0=spill0)
    m.protect_p = True
    R = Runner(m, nt=nt, rtol=1e-8, atol=1e-11, max_chunks=12)
    pts = [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (0.6, 0.6)]
    out_pts = {}
    for ua, ub in pts:
        u = np.array([ub, ua])
        if prot == "I":
            res_i = R.run_I((0, 1), u, U0, receivers=(0,), keep=True)
            r = res_i[0]
            tc = res_i["traj"][:, 0]
            conv = bool(r["eq_converged"])
        else:
            r = R.run_II(0, (1,), u, keep=True)
            tc = r["traj"][:, 0]
            conv = None
        m_c = np.ones(2, np.int64)
        oc = m.observe(tc, u, m_c, 0)
        sa_max = float(np.max(oc["met"][1][:, 0]))
        a_max = float(np.max(tc[:, m._b(0) + 2 + 1]))
        o = {}
        for lev, d in r["levels"].items():
            az = np.max(np.abs(d["z"]), axis=0)
            for nm, v in zip(d["names"], az):
                o[f"{lev}:{nm}"] = float(v)
        out_pts[f"uA{ua}_uB{ub}"] = dict(obs=o, D_phys=float(r["D_phys"]), conv=conv,
                                         sa_max=sa_max, a_max=a_max,
                                         internal=max(v for k, v in o.items() if k.split(":")[0] in ("info", "met", "reg")))
    return dict(label=label, strK=strK, str_r=str_r, spill0=spill0,
                rule="liebig" if liebig else "product", Nin=Nin, prot=prot, nt=nt, pts=out_pts)


def stringent_twin():
    tm = Timer()
    print("=== 2. stringent_twin ===", flush=True)
    variants = [
        ("default_s100", 0.0, False, 100.0),
        ("strC_K2_s100", 2.0, False, 100.0),
        ("strC_K2_s0", 2.0, False, 0.0),
        ("strC_K1_s0", 1.0, False, 0.0),
        ("strC_K4_s0", 4.0, False, 0.0),
        ("strCR_K2_s100", 2.0, True, 100.0),
        ("strCR_K2_s0", 2.0, True, 0.0),
    ]
    # Check steady-state alone nitrogen demand & joint-only window for each variant
    windows = []
    for name, strK, str_r, s0 in variants:
        m = ha.twin(Nin=600.0, liebig=True, sigN=3.0, strK=strK, str_r=str_r, spill0=s0)
        R = Runner(m, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
        dem = {}
        nsw = {}
        for u in (0.2, 0.6):
            y = R.alone_ss(0, u)
            o = ha.observe_traj(y[None, :], np.array([u, 0.0]), 0, m.par)[0]
            sa = float(1.0 - o[8])
            nsw[u] = float(m.par.KN * sa / (1.0 - sa))
            dem[u] = float(m.par.nn * (o[2] + m.par.sigN[0] * o[4]) * m.density(y, 0))
        nin_ofat = (dem[0.6] + dem[0.2]) / m.par.k + max(nsw[0.6], nsw[0.2])
        nin_joint = 2.0 * dem[0.6] / m.par.k + nsw[0.6]
        windows.append(dict(name=name, strK=strK, str_r=str_r, spill0=s0,
                            Nin_ofat=nin_ofat, Nin_joint=nin_joint,
                            width=nin_joint - nin_ofat, width_pct=100.0 * (nin_joint - nin_ofat) / nin_joint))

    jobs = []
    for name, strK, str_r, s0 in variants:
        jobs.append((name, strK, str_r, s0, True, 480.0, "I", 24001))
        jobs.append((name, strK, str_r, s0, False, 480.0, "I", 24001))
        jobs.append((name, strK, str_r, s0, True, 490.0, "II", 24001))
        jobs.append((name, strK, str_r, s0, False, 490.0, "II", 24001))
    # Temporal convergence check on strCR_K2_s0 (zero artificial dissipation!)
    for nt in (601, 3001, 24001, 120001):
        jobs.append((f"dtcheck_strCR_s0_nt{nt}", 2.0, True, 0.0, True, 480.0, "I", nt))
        jobs.append((f"dtcheck_strCR_s0_nt{nt}", 2.0, True, 0.0, True, 490.0, "II", nt))
    rows = pmap(_stringent_job, jobs, batch=1)
    for r in rows:
        if r["label"].startswith("dtcheck"):
            j = r["pts"]["uA0.6_uB0.6"]
            print(f"  {r['label']:26s} P{r['prot']}: lam={j['obs']['cell:lam']:.4f}, sa_max={j['sa_max']:.4f}, a_max={j['a_max']:.2f}", flush=True)
        else:
            a = r["pts"]["uA0.6_uB0.2"]; b = r["pts"]["uA0.2_uB0.6"]; j = r["pts"]["uA0.6_uB0.6"]
            print(f"  {r['label']:14s} {r['rule'][:4]} Nin={r['Nin']:.0f} P{r['prot']}: "
                  f"lam=({a['obs']['cell:lam']:.3f},{b['obs']['cell:lam']:.3f}->{j['obs']['cell:lam']:.3f}) "
                  f"p=({a['obs']['cell:p']:.3f}->{j['obs']['cell:p']:.3f}) "
                  f"sa_max={j['sa_max']:.4f} a_max={j['a_max']:.2f}", flush=True)
    res = dict(windows=windows, rows=rows, runtime_s=tm())
    save("stringent_twin", res, sub="R")
    print("stringent_twin done in", tm(), "s", flush=True)
    return res


# ================================================================ 3. tier3_diag
def tier3_diag():
    tm = Timer()
    print("=== 3. tier3_diag ===", flush=True)
    out = {}
    for key in ("yeast", "ecoli", "lactis"):
        sc = sm.Scenario(key)
        S_star, Sin, J_star, R_J = sc.S_star, sc.Sin, sc.J_star, sc.R_J
        alpha = (Sin - S_star) / S_star
        k = sm.K_DIL
        # Exact 2x2 chemostat Jacobian for (S, b) under mu = (k+m)(J/J*) - m:
        #   dS/dt = k(Sin - S) - nB* b J(S)
        #   db/dt = ((k+m)(J(S)/J*) - (k+m)) b
        # At (S*, 1): J_SS = -k(1 + alpha R_J), J_Sb = -k(Sin - S*), J_bS = (k+m) R_J / S*, J_bb = 0
        # trace = -k(1 + alpha R_J), det = k(k+m) alpha R_J
        eig_by_m = {}
        for m_frac in (0.0, 0.1, 0.5, 1.0):
            tr = -k * (1.0 + alpha * R_J)
            det = k * k * (1.0 + m_frac) * alpha * R_J
            disc = tr * tr - 4.0 * det
            if disc >= 0:
                l1 = 0.5 * (tr + np.sqrt(disc))
                l2 = 0.5 * (tr - np.sqrt(disc))
                slow_over_k = -l1 / k
                fast_over_k = -l2 / k
            else:
                slow_over_k = -0.5 * tr / k
                fast_over_k = -0.5 * tr / k
            # Residual fraction remaining after 10 residence times (T = 10/k)
            rem10 = float(np.exp(-10.0 * slow_over_k))
            eig_by_m[f"m_{m_frac:g}k"] = dict(slow_over_k=float(slow_over_k), fast_over_k=float(fast_over_k),
                                               tau_relax_res_times=float(1.0 / slow_over_k),
                                               rem_after_10_res=rem10)
        # Load elasticity & substrate-load interaction of J(S, u_B) near operating S*
        load_rng = {"yeast": (0.8, 1.0, 1.2, 1.6), "ecoli": (0.5, 1.0, 1.5, 2.0), "lactis": (1.0, 1.05, 1.1, 1.15, 1.2)}[key]
        J_grid = {}
        for uB in load_rng:
            row_s = {}
            for sfac in (0.9, 0.95, 1.0, 1.05, 1.1):
                try:
                    _, Jv, _ = sc.internal_ss(sfac * S_star, load=uB, x0=sc.x_star)
                    row_s[f"S_{sfac:g}"] = float(Jv)
                except Exception:
                    row_s[f"S_{sfac:g}"] = None
            J_grid[f"uB_{uB:g}"] = row_s
        # Local substrate elasticity R_J(uB) across the load range
        RJ_by_load = {}
        for uB in load_rng:
            try:
                _, Jp, _ = sc.internal_ss(1.01 * S_star, load=uB, x0=sc.x_star)
                _, Jm, _ = sc.internal_ss(0.99 * S_star, load=uB, x0=sc.x_star)
                RJ_by_load[f"uB_{uB:g}"] = float((np.log(Jp) - np.log(Jm)) / (np.log(1.01) - np.log(0.99)))
            except Exception:
                RJ_by_load[f"uB_{uB:g}"] = None
        out[key] = dict(S_star=float(S_star), Sin=float(Sin), alpha_Sin_minus_S_over_S=float(alpha),
                        J_star=float(J_star), R_J_elasticity=float(R_J), alpha_times_RJ=float(alpha * R_J),
                        eigenvalues=eig_by_m, J_grid=J_grid, RJ_by_load=RJ_by_load)
        print(f"  {key:7s}: S*={S_star:.4g}, Sin={Sin:.4g}, alpha={alpha:.4g}, R_J={R_J:.4g}, "
              f"alpha*R_J={alpha*R_J:.4g}, slow/k(m=0)={eig_by_m['m_0k']['slow_over_k']:.4g}, "
              f"slow/k(m=k)={eig_by_m['m_1k']['slow_over_k']:.4g}, "
              f"tau_relax(m=0)={eig_by_m['m_0k']['tau_relax_res_times']:.2f} res.times, "
              f"rem10(m=0)={eig_by_m['m_0k']['rem_after_10_res']:.3f}, "
              f"rem10(m=k)={eig_by_m['m_1k']['rem_after_10_res']:.3f}", flush=True)
        print(f"    RJ_by_load: {RJ_by_load}", flush=True)
        for uB, rs in J_grid.items():
            print(f"    {uB}: " + ", ".join(f"{k_}={v_:.4g}" if v_ is not None else f"{k_}=FAIL" for k_, v_ in rs.items()), flush=True)

    # L. lactis steady-state S*(uB) solving J(S, uB) = J* (exact steady state, independent of m_B)
    sc = sm.Scenario("lactis")
    from scipy.optimize import brentq
    s_of_u = {}
    for uB in (1.0, 1.05, 1.1, 1.15, 1.2):
        def f_j(S_val):
            _, Jv, _ = sc.internal_ss(S_val, load=uB, x0=sc.x_star)
            return Jv - sc.J_star
        try:
            lo, hi = 0.05 * sc.S_star, 5.0 * sc.S_star
            flo, fhi = f_j(lo), f_j(hi)
            sb = float(brentq(f_j, lo, hi, xtol=1e-9)) if flo * fhi < 0 else None
        except Exception:
            sb = None
        s_of_u[f"uB_{uB:g}"] = dict(S_ss=sb, J_at_Sstar=float(sc.internal_ss(sc.S_star, load=uB, x0=sc.x_star)[1]))
    out["lactis_load_response"] = s_of_u
    print("  L. lactis J(S*, uB) and S_ss(uB):", s_of_u, flush=True)
    save("tier3_diag", out, sub="R")
    print("tier3_diag done in", tm(), "s", flush=True)
    return out


# ================================================================ 4. empirical_floor
def empirical_floor():
    tm = Timer()
    print("=== 4. empirical_floor ===", flush=True)
    import experiments.R_biosystems as rb
    p_aa = os.path.join(ROOT, "data/E8/piccardi2019/pnas.1906172116.sd03.xlsx")
    df_aa = _load_piccardi(p_aa, "Figure S8 A-D", code_col=19)
    orig_floor = rb.FLOOR
    out = {}
    for fl in (0.05, 0.10, 0.15, 0.20):
        rb.FLOOR = fl
        res = _analyze_medium(df_aa, f"AA_floor_{fl}")
        row = {}
        for rule in ("range", "2sd"):
            r = res["by_rule"][rule]
            ca = r["auc"]["coalitions"]
            ct = r["time_sup"]["coalitions"]
            row[rule] = dict(
                delta_auc=r["delta_auc"],
                delta_time=r["delta_time"],
                null_loo_auc=r["null_loo_auc"],
                Oa_to_Ct_auc=ca["Oa->Ct"],
                AtOa_to_Ct_auc=ca["At+Oa->Ct"],
                Oa_to_Ct_time=ct["Oa->Ct"]["z"],
                At_to_Ct_time=ct["At->Ct"]["z"],
                AtOa_to_Ct_time=ct["At+Oa->Ct"]["z"],
                Ct_to_Oa_auc=ca["Ct->Oa"],
                CtMs_to_Oa_auc=ca["Ct+Ms->Oa"],
                AtCtMs_to_Oa_auc=ca["At+Ct+Ms->Oa"],
                Ct_to_Oa_time=ct["Ct->Oa"]["z"],
                n_rec_nh_auc=r["auc"]["n_rec_non_hereditary"],
                n_rec_nh_time=r["time_sup"]["n_rec_non_hereditary"],
                n_rec_nc_auc=r["auc"]["n_rec_non_composable"],
                n_rec_nc_time=r["time_sup"]["n_rec_non_composable"],
                ct_nh_auc=bool(ca["Oa->Ct"]["v"] > 1.0 and ca["At+Oa->Ct"]["v"] <= 1.0),
                ct_nh_time=bool(max(ct["Oa->Ct"]["v"], ct["At->Ct"]["v"]) > 1.0 and ct["At+Oa->Ct"]["v"] <= 1.0),
                oa_nc_auc=bool(max(ca["At->Oa"]["v"], ca["Ct->Oa"]["v"], ca["Ms->Oa"]["v"]) <= 1.0 and ca["At+Ct+Ms->Oa"]["v"] > 1.0),
            )
        out[f"floor_{fl:.2f}"] = row
        r0 = row["range"]
        print(f"  floor={fl:.2f} (range): d_AUC={[round(r0['delta_auc'][s],3) for s in SP]} | "
              f"Oa->Ct={r0['Oa_to_Ct_auc']['z']:.2f} { [round(x,2) for x in r0['Oa_to_Ct_auc']['z_boot95']] } -> "
              f"At+Oa->Ct={r0['AtOa_to_Ct_auc']['z']:.2f} { [round(x,2) for x in r0['AtOa_to_Ct_auc']['z_boot95']] } "
              f"NH(AUC/time)={r0['ct_nh_auc']}/{r0['ct_nh_time']} | "
              f"Oa NC(AUC)={r0['oa_nc_auc']} (Ct->Oa={r0['Ct_to_Oa_auc']['z']:.2f}, full={r0['AtCtMs_to_Oa_auc']['z']:.2f})", flush=True)
    rb.FLOOR = orig_floor
    save("empirical_floor", dict(floors=out, runtime_s=tm()), sub="R")
    print("empirical_floor done in", tm(), "s", flush=True)
    return out


# ================================================================ 5. catalytic + stringent (Major 3)
def _catstr_job(label, strK, str_r, spill0, catN, liebig, Nin, prot, nt):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0, catN=catN, strK=strK, str_min=0.0, str_r=str_r, spill0=spill0)
    m.protect_p = True
    R = Runner(m, nt=nt, rtol=1e-8, atol=1e-11, max_chunks=12)
    pts = [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (0.6, 0.6)]
    out_pts = {}
    for ua, ub in pts:
        u = np.array([ub, ua])
        if prot == "I":
            res_i = R.run_I((0, 1), u, U0, receivers=(0,), keep=True)
            r = res_i[0]
            tc, ta = res_i["traj"][:, 0], res_i["traj"][:, 1]
            conv = bool(r["eq_converged"])
        else:
            r = R.run_II(0, (1,), u, keep=True)
            tc, ta = r["traj"][:, 0], r["traj"][:, 1]
            conv = None
        m_c = np.ones(2, np.int64)
        oc = m.observe(tc, u, m_c, 0)
        sa_max = float(np.max(oc["met"][1][:, 0]))
        a_max = float(np.max(tc[:, m._b(0) + 2 + 1]))
        sc = _score_from_trajs(R, tc, ta, u, 0)
        o_rel = sc["rel10"]["obs"]
        o_abs = sc["abs10"]["obs"]
        int_rel = max(v for k, v in o_rel.items() if k.split(":")[0] in ("info", "met", "reg"))
        int_abs = max(v for k, v in o_abs.items() if k.split(":")[0] in ("info", "met", "reg"))
        out_pts[f"uA{ua}_uB{ub}"] = dict(
            obs=o_rel, obs_abs10=o_abs,
            D_phys=float(r["D_phys"]), D_phys_abs10=float(sc["abs10"]["Dphys"]),
            internal_rel10=int_rel, internal_abs10=int_abs,
            conv=conv, sa_max=sa_max, a_max=a_max,
        )
    return dict(label=label, strK=strK, str_r=str_r, spill0=spill0, catN=catN,
                rule="liebig" if liebig else "product", Nin=Nin, prot=prot, nt=nt, pts=out_pts)


def _catstr_grid_row(Nin, liebig, prot, a):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0, catN=True, strK=2.0, str_min=0.0, str_r=True, spill0=0.0)
    m.protect_p = True
    R = Runner(m, nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
    row = []
    for ub in UG13:
        u = np.array([ub, UG13[a]])
        if prot == "I":
            res = R.run_I((0, 1), u, U0, receivers=(0,), keep=True)
            tc, ta = res["traj"][:, 0], res["traj"][:, 1]
        else:
            res = R.run_II(0, (1,), u, keep=True)
            tc, ta = res["traj"][:, 0], res["traj"][:, 1]
        sc = _score_from_trajs(R, tc, ta, u, 0)
        row.append(dict(rel10=sc["rel10"]["obs"], abs10=sc["abs10"]["obs"]))
    return row


def catalytic_stringent():
    tm = Timer()
    print("=== 5. catalytic_stringent ===", flush=True)
    variants = [
        ("cat_strC_K1_s0", 1.0, False, 0.0, True),
        ("cat_strC_K2_s0", 2.0, False, 0.0, True),
        ("cat_strCR_K1_s0", 1.0, True, 0.0, True),
        ("cat_strCR_K2_s0", 2.0, True, 0.0, True),
        ("cat_strCR_K2_s100", 2.0, True, 100.0, True),
    ]
    jobs = []
    for name, strK, str_r, s0, catN in variants:
        for Nin, prot in ((480.0, "I"), (480.0, "II"), (490.0, "II")):
            for lb in (True, False):
                jobs.append((name, strK, str_r, s0, catN, lb, Nin, prot, 24001))
    # Temporal convergence check on cat_strCR_K2_s0
    for nt in (601, 3001, 24001, 120001):
        jobs.append((f"dtcheck_catstrCR_s0_nt{nt}", 2.0, True, 0.0, True, True, 480.0, "I", nt))
        jobs.append((f"dtcheck_catstrCR_s0_nt{nt}", 2.0, True, 0.0, True, True, 490.0, "II", nt))
    rows = pmap(_catstr_job, jobs, batch=1)
    for r in rows:
        if r["label"].startswith("dtcheck"):
            j = r["pts"]["uA0.6_uB0.6"]
            print(f"  {r['label']:28s} P{r['prot']}: lam={j['obs']['cell:lam']:.4f}, p={j['obs']['cell:p']:.4f}, sa_max={j['sa_max']:.4f}", flush=True)
        else:
            a = r["pts"]["uA0.6_uB0.2"]; b = r["pts"]["uA0.2_uB0.6"]; j = r["pts"]["uA0.6_uB0.6"]
            print(f"  {r['label']:18s} {r['rule'][:4]} Nin={r['Nin']:.0f} P{r['prot']}: "
                  f"lam=({a['obs']['cell:lam']:.3f},{b['obs']['cell:lam']:.3f}->{j['obs']['cell:lam']:.3f}) "
                  f"p=({a['obs']['cell:p']:.3f},{b['obs']['cell:p']:.3f}->{j['obs']['cell:p']:.3f}) "
                  f"pop={j['obs']['pop:n']:.3f} int(rel/abs)={j['internal_rel10']:.2f}/{j['internal_abs10']:.2f} sa={j['sa_max']:.3f}", flush=True)

    # Full 13x13 grids for cat_strCR_K2_s0 at Nin=490 Protocol II (Liebig & product) and Nin=480 Protocol I (Liebig)
    g_cfgs = [(490.0, True, "II"), (490.0, False, "II"), (480.0, True, "I")]
    g_rows = pmap(_catstr_grid_row, [(c[0], c[1], c[2], a) for c in g_cfgs for a in range(len(UG13))], batch=1)
    grids = {}
    k = 0
    for Nin, lb, prot in g_cfgs:
        rr = g_rows[k:k + len(UG13)]; k += len(UG13)
        rule = "liebig" if lb else "product"
        tag = f"Nin{Nin:g}_{rule}_{prot}"
        d = dict(Nin=Nin, rule=rule, protocol=prot, obs={})
        for ob_name, key_list, sc_nm in [
            ("cell:lam", ["cell:lam"], "rel10"),
            ("cell:p", ["cell:p"], "rel10"),
            ("pop:n", ["pop:n"], "rel10"),
            ("internal_rel10", ["info:e", "met:Echarge", "met:si", "reg:r", "reg:fr", "reg:stress"], "rel10"),
            ("internal_abs10", ["info:e", "met:Echarge", "met:si", "reg:r", "reg:fr", "reg:stress"], "abs10"),
        ]:
            G = np.maximum.reduce([
                np.array([[rr[a][b][sc_nm][ky] for b in range(len(UG13))] for a in range(len(UG13))])
                for ky in key_list
            ])
            if ob_name == "cell:p":
                G[:, 0] = 0.0
            f = ms.four_layer(G, I0_13, I0_13)
            ia, ib = np.unravel_index(int(np.argmax(G)), G.shape)
            bx = ms.pareto_boxes(G, I0_13, I0_13)
            d["obs"][ob_name] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"],
                                     argmax=[float(UG13[ia]), float(UG13[ib])], n_boxes=len(bx))
        grids[tag] = d
        print(f"  GRID {tag}:", {k_: [round(v_[q], 3) for q in ("M0", "MA", "MB", "MAB")] + [f"box={v_['n_boxes']}"]
                                   for k_, v_ in d["obs"].items()}, flush=True)

    res = dict(rows=rows, grids=grids, runtime_s=tm())
    save("catalytic_stringent", res, sub="R")
    print("catalytic_stringent done in", tm(), "s", flush=True)
    return res


# ================================================================ 6. Table 3 abs10 internal layers (Major 2)
def _t3_row(Nin, liebig, prot, a):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=3.0)
    m.protect_p = True
    R = Runner(m, nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
    row = []
    for ub in UG13:
        s0, _, _ = _run_pair_schemes(R, np.array([ub, UG13[a]]), prot)
        row.append(dict(rel10=s0["rel10"]["obs"], abs10=s0["abs10"]["obs"], logit10=s0["logit10"]["obs"]))
    return row


def table3_abs10():
    tm = Timer()
    print("=== 6. table3_abs10 ===", flush=True)
    cfgs = [(480.0, True, "I"), (480.0, False, "I"), (490.0, True, "II"), (490.0, False, "II")]
    rows = pmap(_t3_row, [(c[0], c[1], c[2], a) for c in cfgs for a in range(len(UG13))], batch=1)
    out = {}
    k = 0
    int_keys = ["info:e", "met:Echarge", "met:si", "reg:r", "reg:fr", "reg:stress"]
    for Nin, lb, prot in cfgs:
        rr = rows[k:k + len(UG13)]; k += len(UG13)
        rule = "liebig" if lb else "product"
        tag = f"Nin{Nin:g}_{rule}_{prot}"
        d = {}
        for sc in ("rel10", "abs10", "logit10"):
            G = np.maximum.reduce([
                np.array([[rr[a][b][sc][ky] for b in range(len(UG13))] for a in range(len(UG13))])
                for ky in int_keys
            ])
            f = ms.four_layer(G, I0_13, I0_13)
            ia, ib = np.unravel_index(int(np.argmax(G)), G.shape)
            d[f"internal_{sc}"] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"],
                                       argmax=[float(UG13[ia]), float(UG13[ib])])
            # Also met:Echarge alone
            G_sa = np.array([[rr[a][b][sc]["met:Echarge"] for b in range(len(UG13))] for a in range(len(UG13))])
            fsa = ms.four_layer(G_sa, I0_13, I0_13)
            d[f"met_sa_{sc}"] = dict(M0=fsa["M0"], MA=fsa["MA"], MB=fsa["MB"], MAB=fsa["MAB"])
        out[tag] = d
        print(f"  {tag:20s}: int_rel10={[round(d['internal_rel10'][q],2) for q in ('M0','MA','MB','MAB')]} | "
              f"int_abs10={[round(d['internal_abs10'][q],2) for q in ('M0','MA','MB','MAB')]} (argmax={d['internal_abs10']['argmax']}) | "
              f"sa_abs10={[round(d['met_sa_abs10'][q],2) for q in ('M0','MA','MB','MAB')]}", flush=True)
    save("table3_abs10", dict(cases=out, runtime_s=tm()), sub="R")
    print("table3_abs10 done in", tm(), "s", flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["floor", "tier3", "stringent", "bounded"]
    mp = {"bounded": bounded_scaling, "stringent": stringent_twin, "tier3": tier3_diag,
          "floor": empirical_floor, "catstr": catalytic_stringent, "table3abs": table3_abs10}
    for w in which:
        mp[w]()
