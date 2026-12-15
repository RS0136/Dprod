"""Additional post-hoc analyses:
  1. twin_fine      : Temporally resolved (dt=0.25 min, nt=24001) 13x13 host-aware twin grids
                      at Nin in {600, 520, 490, 480} x {liebig, product} x {I, II},
                      plus temporal-resolution convergence audit (dt = 10, 2, 1, 0.25, 0.05 min).
  2. sens_fine      : Temporally resolved (dt=0.25 min) sigma_N and dissipation s0 sensitivity.
  3. asymmetry_fine : Temporally resolved (dt=0.25 min) 7x7 twin grids (Nin=600,520,480,455,420)
                      for per-observable H2c asymmetry (D_phys, met, lam, p, pop), alone steady-state
                      switching thresholds/ceilings, and converged exposure-calibrated quadrants.
  4. empirical      : Unified analysis of Piccardi et al. (2019) AA (Dataset S3, Fig S8 A-D)
                      and MWF (Dataset S2, Fig 1A-D) 15-community colony-count datasets, with
                      C1 monoculture survival screening, C3 null checks, both AUC and time-resolved
                      observables, tolerance sensitivity, and replicate uncertainty intervals.

Usage: PYTHONPATH=. .venv/bin/python experiments/R_biosystems.py [empirical twin_fine sens_fine asymmetry_fine]
"""
from __future__ import annotations

import itertools
import os
import sys
import warnings

import numpy as np
import openpyxl
import pandas as pd

from common import ROOT, Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.protocols import PHYS, Runner

RK_FINE = dict(nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
UG13 = np.round(np.linspace(0.0, 0.6, 13), 10)
I0_13 = 4
UG7 = np.round(np.linspace(0.0, 0.6, 7), 10)
I0_7 = 2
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


# ================================================================ 1. twin_fine
def _twin_row(Nin, liebig, prot, a):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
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
        ss = {f"{lev}:{nm}": float(v["ss"][k]) for lev, v in r["levels"].items() for k, nm in enumerate(v["names"])}
        out.append(dict(obs=_obs(R, r), tau=r["tau"], conv=conv, ss=ss,
                        alone_ok=bool(R.alone_ok(0, ub) and R.alone_ok(1, UG13[a]))))
    return out


def _dt_conv_job(Nin, liebig, prot, ua, ub):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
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


def twin_fine():
    tm = Timer()
    cfgs = [(Nin, lb, prot) for lb in (True, False) for Nin in (600.0, 520.0, 490.0, 480.0) for prot in ("I", "II")]
    rows = pmap(_twin_row, [(c[0], c[1], c[2], a) for c in cfgs for a in range(len(UG13))], batch=1)
    res = {}
    k = 0
    for Nin, lb, prot in cfgs:
        rr = rows[k:k + len(UG13)]; k += len(UG13)
        keys = list(rr[0][0]["obs"].keys())
        d = dict(Nin=Nin, rule="liebig" if lb else "product", protocol=prot, dt=0.25, nt=24001, obs={})
        G = {key: np.array([[rr[a][b]["obs"][key] for b in range(len(UG13))] for a in range(len(UG13))]) for key in keys}
        if "cell:p" in G:
            G["cell:p"][:, 0] = 0.0
        G["phys_no_p"] = np.maximum.reduce([G[key] for key in keys if key.split(":")[0] in PHYS and key != "cell:p"])
        G["internal"] = np.maximum.reduce([G[key] for key in keys if key.split(":")[0] in ("info", "met", "reg")])
        G["external"] = np.maximum.reduce([G["cell:lam"], G["pop:n"], G["cell:p"]])
        for key, s in G.items():
            f = ms.four_layer(s, I0_13, I0_13)
            ia, ib = np.unravel_index(int(np.argmax(s)), s.shape)
            d["obs"][key] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"],
                                 argmax=[float(UG13[ia]), float(UG13[ib])],
                                 n_gt1=int((s > 1).sum()),
                                 interior=bool(0 < ia < len(UG13) - 1 or 0 < ib < len(UG13) - 1))
        d["n_points"] = len(UG13) ** 2
        d["n_breakdown"] = int(sum(np.isfinite(rr[a][b]["tau"]) for a in range(len(UG13)) for b in range(len(UG13))))
        d["n_eq_unconverged"] = None if prot == "II" else int(sum(not rr[a][b]["conv"] for a in range(len(UG13)) for b in range(len(UG13))))
        d["n_alone_unconverged"] = int(sum(not rr[a][b]["alone_ok"] for a in range(len(UG13)) for b in range(len(UG13))))
        d["grids"] = {key: G[key] for key in ("cell:lam", "pop:n", "cell:p", "internal", "external", "phys_no_p", "env:Nsh")}
        d["pareto"] = {key: [dict(uA=[UG13[a0], UG13[a1]], uB=[UG13[b0], UG13[b1]])
                             for a0, a1, b0, b1 in ms.pareto_boxes(G[key], I0_13, I0_13)]
                       for key in ("cell:lam", "cell:p", "internal", "external")}
        res[f"Nin{Nin:g}_{d['rule']}_{prot}"] = d
        print(f"twin_fine Nin={Nin:g} {d['rule']:7s} P{prot}:",
              {key: [float("%.3g" % d["obs"][key][q]) for q in ("M0", "MA", "MB", "MAB")]
               for key in ("cell:lam", "pop:n", "cell:p", "internal")},
              "nbox(lam,int)=", (len(d["pareto"]["cell:lam"]), len(d["pareto"]["internal"])),
              "unconv=", d["n_eq_unconverged"], flush=True)
    # Convergence audit over dt
    cjobs = [(480.0, lb, prot, ua, ub) for lb in (True, False) for prot in ("I", "II")
             for ua, ub in ((0.6, 0.2), (0.2, 0.6), (0.45, 0.55), (0.6, 0.6))]
    cjobs += [(490.0, lb, "II", ua, ub) for lb in (True, False) for ua, ub in ((0.6, 0.2), (0.6, 0.6))]
    res["dt_convergence"] = pmap(_dt_conv_job, cjobs, batch=1)
    res["grid"] = dict(u=UG13, nominal=U0)
    res["runtime_s"] = tm()
    save("twin_fine", res, sub="R")
    print("twin_fine done in", tm(), "s", flush=True)
    return res


# ================================================================ 2. sens_fine
PTS = [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (0.6, 0.6)]


def _budget_window(sigN):
    """Exact nitrogen-balance feeds (Liebig) at nominal (0.2,0.2), OFAT (0.6,0.2), and joint (0.6,0.6)."""
    m = ha.twin(Nin=1000.0, liebig=True, sigN=sigN)
    R = Runner(m, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
    k = m.par.k
    info = {}
    for u in (0.2, 0.6):
        y = R.alone_ss(0, u)
        o = ha.observe_traj(y[None, :], np.array([u, 0.0]), 0, m.par)[0]
        dem = float(m.par.nn * (o[2] + m.par.sigN[0] * o[4]) * m.density(y, 0))
        sa = float(1.0 - o[8])
        nsw = float(m.par.KN * sa / (1.0 - sa))
        info[u] = (dem, nsw)
    nin_nom = (2 * info[0.2][0]) / k + info[0.2][1]
    nin_ofat = (info[0.6][0] + info[0.2][0]) / k + max(info[0.6][1], info[0.2][1])
    nin_joint = (2 * info[0.6][0]) / k + info[0.6][1]
    return dict(sigN=sigN, Nin_nom=nin_nom, Nin_ofat=nin_ofat, Nin_joint=nin_joint,
                window_width=nin_joint - nin_ofat, window_rel_pct=100.0 * (nin_joint - nin_ofat) / max(nin_joint, 1e-12))


def _sens_job(label, Nin, liebig, sigN, spill0, prot):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=sigN)
    if spill0 != 100.0:
        pd = m.pd; pd["spill"][0] = spill0
        m = ha.HostAwareModel(pd, names=m.names)
    m.protect_p = True
    # Use dt=0.25 min for all runs except deeply N-limited Liebig nominal equilibrium
    R = Runner(m, nt=24001, rtol=1e-8, atol=1e-11, max_chunks=12)
    d = dict(label=label, Nin=Nin, rule="liebig" if liebig else "product", sigN=sigN, spill0=spill0, protocol=prot, nt=24001, pts={})
    for ua, ub in PTS:
        if prot == "I":
            r = R.run_I((0, 1), np.array([ub, ua]), U0, receivers=(0,), keep=True)[0]
            conv = bool(r["eq_converged"])
        else:
            r = R.run_II(0, (1,), np.array([ub, ua]), keep=True)
            conv = None
        o = _obs(R, r)
        d["pts"][f"uA{ua}_uB{ub}"] = dict(obs=o, D_phys=r["D_phys"], conv=conv,
                                         internal=max(v for k, v in o.items() if k.split(":")[0] in ("info", "met", "reg")))
    return d


def sens_fine():
    tm = Timer()
    # 1. Exact nitrogen-budget joint-only window for sigma_N = 0, 0.5, 1, 2, 3, 4
    windows = [_budget_window(sg) for sg in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)]
    for w in windows:
        print(f"window sigN={w['sigN']:g}: nom={w['Nin_nom']:.2f} ofat={w['Nin_ofat']:.2f} joint={w['Nin_joint']:.2f} width={w['window_width']:.2f} ({w['window_rel_pct']:.2f}%)", flush=True)

    jobs = []
    # 2. Dissipation sweep for both PI and PII at Nin=480, Liebig, sigN=3
    for prot in ("I", "II"):
        for s0 in (10.0, 30.0, 100.0, 300.0, 1000.0):
            jobs.append((f"spill{s0:g}_P{prot}", 480.0, True, 3.0, s0, prot))
    # 3. sigma_N sweep at Nin=480 (product PI & PII; Liebig PI for sigN<=3 where nominal is carbon-limited, and Liebig PII for sigN<=3)
    for sg in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
        jobs.append((f"sigN{sg:g}_prod_PI", 480.0, False, sg, 100.0, "I"))
        jobs.append((f"sigN{sg:g}_prod_PII", 480.0, False, sg, 100.0, "II"))
        if sg <= 3.0:
            jobs.append((f"sigN{sg:g}_liebig_PI", 480.0, True, sg, 100.0, "I"))
            jobs.append((f"sigN{sg:g}_liebig_PII", 480.0, True, sg, 100.0, "II"))
    # 4. Midpoint verification inside the exact joint-only window for EVERY sigma_N > 0 (Liebig PI and product PI)
    for w in windows:
        if w["sigN"] > 0 and w["window_width"] > 0.5:
            mid = round(0.5 * (w["Nin_ofat"] + w["Nin_joint"]), 2)
            jobs.append((f"win_mid_sigN{w['sigN']:g}_L", mid, True, w["sigN"], 100.0, "I"))
            jobs.append((f"win_mid_sigN{w['sigN']:g}_M", mid, False, w["sigN"], 100.0, "I"))
    out = pmap(_sens_job, jobs, batch=1)
    for d in out:
        if d["label"].startswith("spill") or d["label"].startswith("win_mid"):
            j = d["pts"]["uA0.6_uB0.6"]; a = d["pts"]["uA0.6_uB0.2"]; b = d["pts"]["uA0.2_uB0.6"]
            print(f"{d['label']:22s} Nin={d['Nin']:6.2f}: lam=({a['obs']['cell:lam']:.3f},{b['obs']['cell:lam']:.3f}->{j['obs']['cell:lam']:.3f}) "
                  f"p=({a['obs']['cell:p']:.3f}->{j['obs']['cell:p']:.3f}) int=({a['internal']:.2f},{b['internal']:.2f}->{j['internal']:.2f})", flush=True)
    save("sens_fine", dict(windows=windows, rows=out, runtime_s=tm()), sub="R")
    print("sens_fine done in", tm(), "s", flush=True)
    return out


# ================================================================ 3. asymmetry_fine
def _asym_row(Nin, liebig, prot, a, yeq_cache=None):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
    m.protect_p = True
    # Nin=420 Liebig sits on the non-smooth Liebig kink throughout the run; use dt=5.0 min (1201 pts) there
    # and dt=0.25 min (24001 pts) on all other feeds/rules (and dt=1.0 min for Nin=455 Liebig to keep runtime fast).
    nt = 1201 if (Nin <= 420.0 and liebig) else (6001 if (Nin <= 455.0 and liebig) else 24001)
    R = Runner(m, nt=nt, rtol=1e-8, atol=1e-11, max_chunks=12)
    if yeq_cache is not None:
        R._eq[yeq_cache[0]] = yeq_cache[1]
    out = []
    for ub in UG7:
        u = np.array([ub, UG7[a]])
        if prot == "I":
            res = R.run_I((0, 1), u, U0, keep=True)
            r0, r1 = res[0], res[1]
            o0, o1 = _obs(R, r0), _obs(R, r1)
            dphys0 = max(v for k, v in o0.items() if k.split(":")[0] in PHYS and k != "cell:p")
            dphys1 = max(v for k, v in o1.items() if k.split(":")[0] in PHYS and k != "cell:p")
            conv = bool(r0["eq_converged"])
        else:
            r0 = R.run_II(0, (1,), u, keep=True)
            o0, o1 = _obs(R, r0), None
            dphys0 = max(v for k, v in o0.items() if k.split(":")[0] in PHYS and k != "cell:p")
            dphys1 = None
            conv = None
        raw_env = dict(zip(r0["levels"]["env"]["names"], r0["levels"]["env"]["raw"]))
        out.append(dict(obs=o0, obs_rev=o1, Dphys=dphys0, Dphys_rev=dphys1, raw_env=raw_env,
                        tau=r0["tau"], conv=conv, dt=6000.0 / (nt - 1)))
    return out


def _tcal_job(Nin, liebig, ub):
    warnings.filterwarnings("ignore")
    m = ha.twin(Nin=Nin, liebig=liebig)
    R = Runner(m, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
    return dict(Nsh=R.tcal(0, ub, "Nsh", nit=16))


def asymmetry_fine():
    tm = Timer()
    # Alone steady state table (proves N_switch(u) rises with u while ceiling falls with u)
    m0 = ha.twin(Nin=480.0, liebig=True)
    R0 = Runner(m0, nt=601, rtol=1e-8, atol=1e-11, max_chunks=12)
    alone_curve = []
    for u in UG7:
        y = R0.alone_ss(0, u)
        o = ha.observe_traj(y[None, :], np.array([u, 0.0]), 0, m0.par)[0]
        sa = float(1.0 - o[8])
        a_val = float(y[m0._b(0) + 2 + 1])
        n_sw = float(m0.par.KN * sa / (1.0 - sa))
        dem = float(m0.par.nn * (o[2] + m0.par.sigN[0] * o[4]) * m0.density(y, 0))
        alone_curve.append(dict(u=float(u), a=a_val, s_a=sa, ceiling_10pct=float(10.0 * (1.0 / sa - 1.0)),
                                N_switch=n_sw, N_demand=dem, density=float(m0.density(y, 0))))

    cfgs = [(Nin, lb) for Nin in (600.0, 520.0, 480.0, 455.0, 420.0) for lb in (True, False)]
    # Precompute coupled_eq once for 420 Liebig (using max_chunks=2 since it sits on neutral line) so 7 workers don't repeat it
    eq420 = None
    m420 = ha.twin(Nin=420.0, liebig=True)
    R420 = Runner(m420, nt=601, rtol=1e-8, atol=1e-11, max_chunks=2)
    R420.coupled_eq((0, 1), U0, with_alone=True)
    eq420 = next(iter(R420._eq.items()))
    print("precomputed eq420 in", tm(), "s, converged=", eq420[1][1], flush=True)

    jobs = [(c[0], c[1], prot, a, eq420 if (c[0] == 420.0 and c[1] and prot == "I") else None)
            for c in cfgs for prot in ("I", "II") for a in range(len(UG7))]
    rows = pmap(_asym_row, jobs, batch=1)
    tcs = pmap(_tcal_job, [(c[0], c[1], ub) for c in cfgs for ub in UG7], batch=1)

    configs = []
    k = 0
    for ci, (Nin, lb) in enumerate(cfgs):
        rI = rows[k:k + len(UG7)]; rII = rows[k + len(UG7):k + 2 * len(UG7)]; k += 2 * len(UG7)
        tc = tcs[ci * len(UG7):(ci + 1) * len(UG7)]
        rule = "liebig" if lb else "product"
        cfg_out = dict(Nin=Nin, rule=rule, tcal=[t["Nsh"] for t in tc])
        # Quadrants & matrix (for Fig 3a/b)
        for prot, rr in (("I", rI), ("II", rII)):
            Dphys = np.array([[rr[a][b]["Dphys"] for b in range(len(UG7))] for a in range(len(UG7))])
            Denv_cal = np.zeros_like(Dphys)
            for a in range(len(UG7)):
                for b in range(len(UG7)):
                    dc = tc[b]["Nsh"]
                    Denv_cal[a, b] = rr[a][b]["raw_env"]["Nsh"] / dc if np.isfinite(dc) and dc > 0 else 0.0
            cfg_out[f"Dphys_{prot}"] = Dphys
            cfg_out[f"Denv_cal_{prot}"] = Denv_cal
            cfg_out[f"quadrants_{prot}"] = dict(
                in_in=int(((Denv_cal <= 1) & (Dphys <= 1)).sum()),
                out_in=int(((Denv_cal > 1) & (Dphys <= 1)).sum()),
                in_out=int(((Denv_cal <= 1) & (Dphys > 1)).sum()),
                out_out=int(((Denv_cal > 1) & (Dphys > 1)).sum()),
            )
            # Layer matrix by level
            mat = {}
            for lev in ("env", "info", "met", "reg", "cell", "pop"):
                keys_l = [kk for kk in rr[0][0]["obs"] if kk.split(":")[0] == lev and kk != "cell:p"]
                G = np.maximum.reduce([np.array([[rr[a][b]["obs"][kk] for b in range(len(UG7))] for a in range(len(UG7))]) for kk in keys_l])
                f = ms.four_layer(G, I0_7, I0_7)
                mat[lev] = {q: f[q] for q in ("M0", "MA", "MB", "MAB")}
            cfg_out[f"matrix_{prot}"] = mat

        # Per-observable asymmetry under Protocol I
        asym = {}
        for name, getter in [("D_phys", lambda rec: (rec["Dphys"], rec["Dphys_rev"])),
                             ("met:Echarge", lambda rec: (rec["obs"]["met:Echarge"], rec["obs_rev"]["met:Echarge"])),
                             ("cell:lam", lambda rec: (rec["obs"]["cell:lam"], rec["obs_rev"]["cell:lam"])),
                             ("pop:n", lambda rec: (rec["obs"]["pop:n"], rec["obs_rev"]["pop:n"])),
                             ("cell:p", lambda rec: (rec["obs"]["cell:p"], rec["obs_rev"]["cell:p"]))]:
            n_ok = n_tot = 0
            for a in range(len(UG7)):
                for b in range(len(UG7)):
                    if a == b:
                        continue
                    if name == "cell:p" and (UG7[a] == 0 or UG7[b] == 0):
                        continue
                    v_ab, v_ba = getter(rI[a][b])
                    if max(v_ab, v_ba) > 1e-3 and np.isfinite(v_ab) and np.isfinite(v_ba) and min(v_ab, v_ba) > 0:
                        n_tot += 1
                        n_ok += int(np.sign(np.log(v_ab / v_ba)) == np.sign(UG7[b] - UG7[a]))
                    elif max(v_ab, v_ba) > 1e-3 and np.isfinite(v_ab) and np.isfinite(v_ba):
                        n_tot += 1
                        n_ok += int((v_ab > v_ba and UG7[b] > UG7[a]) or (v_ba > v_ab and UG7[a] > UG7[b]))
            asym[name] = dict(n_ok=n_ok, n=n_tot)
        cfg_out["asymmetry"] = asym
        configs.append(cfg_out)
        print(f"asym Nin={Nin:5.1f} {rule:7s}:", {k_: f"{v_['n_ok']}/{v_['n']}" for k_, v_ in asym.items()},
              "quad_I=", cfg_out["quadrants_I"], "quad_II=", cfg_out["quadrants_II"], flush=True)

    # Aggregate asymmetry across all 10 configs
    totals = {}
    for name in ("D_phys", "met:Echarge", "cell:lam", "pop:n", "cell:p"):
        ok_all = sum(c["asymmetry"][name]["n_ok"] for c in configs)
        n_all = sum(c["asymmetry"][name]["n"] for c in configs)
        ok_lb = sum(c["asymmetry"][name]["n_ok"] for c in configs if c["rule"] == "liebig")
        n_lb = sum(c["asymmetry"][name]["n"] for c in configs if c["rule"] == "liebig")
        ok_pr = sum(c["asymmetry"][name]["n_ok"] for c in configs if c["rule"] == "product")
        n_pr = sum(c["asymmetry"][name]["n"] for c in configs if c["rule"] == "product")
        totals[name] = dict(all=[ok_all, n_all], liebig=[ok_lb, n_lb], product=[ok_pr, n_pr])
    print("ASYMMETRY TOTALS:", totals, flush=True)
    res = dict(alone_curve=alone_curve, configs=configs, totals=totals, grid=dict(u=UG7, nominal=U0), runtime_s=tm())
    save("asymmetry_fine", res, sub="R")
    print("asymmetry_fine done in", tm(), "s", flush=True)
    return res


# ================================================================ 4. empirical
SP = ["At", "Ct", "Ms", "Oa"]
CODES = {1: "At", 2: "Ct", 3: "Ms", 4: "Oa", 5: "At+Ct", 6: "At+Ms", 7: "At+Oa", 8: "Ct+Ms",
         9: "Ct+Oa", 10: "Ms+Oa", 11: "Ct+Ms+Oa", 12: "At+Ms+Oa", 13: "At+Ct+Oa",
         14: "At+Ct+Ms", 15: "At+Ct+Ms+Oa"}
FLOOR = 0.1


def _load_piccardi(xlsx_path, sheet_name, code_col):
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb[sheet_name]
    rows = []
    for r in range(1, ws.max_row + 1):
        if str(ws.cell(r, code_col + 1).value).strip() == "At 1" and isinstance(ws.cell(r, code_col).value, (int, float)):
            code = int(ws.cell(r, code_col).value)
            members = CODES[code].split("+")
            rr = r + 1
            while rr <= ws.max_row and isinstance(ws.cell(rr, code_col).value, (int, float)):
                t = float(ws.cell(rr, code_col).value)
                for si, sp in enumerate(SP):
                    for rep in range(3):
                        v = ws.cell(rr, code_col + 1 + 3 * si + rep).value
                        if isinstance(v, (int, float)) and not np.isnan(v):
                            if sp not in members:
                                raise ValueError(f"value for absent {sp} in {code}")
                            rows.append((code, CODES[code], sp, rep + 1, t, float(v)))
                rr += 1
    return pd.DataFrame(rows, columns=["code", "culture", "species", "rep", "day", "cfu"])


def _auc_log(g):
    g = g.sort_values("day")
    if len(g) < 9:
        return np.nan
    return np.log10(np.trapezoid(g.cfu.values, g.day.values))


def _analyze_medium(df, label):
    df = df.copy()
    df["logcfu"] = np.log10(df.cfu.clip(lower=1.0))
    auc = df.groupby(["culture", "species", "rep"])[["day", "cfu"]].apply(_auc_log).rename("y").reset_index().dropna()

    # C1 self-consistency diagnostics on monocultures
    c1 = {}
    for sp in SP:
        sub = df[(df.culture == sp) & (df.species == sp)]
        fracs = []
        d12 = []
        for rep, g in sub.groupby("rep"):
            g = g.sort_values("day")
            if len(g) >= 2:
                tot = np.trapezoid(g.cfu.values, g.day.values)
                d01 = np.trapezoid(g.cfu.values[:2], g.day.values[:2])
                fracs.append(float(d01 / tot))
            v12 = g[g.day == 12].cfu.values
            if len(v12):
                d12.append(float(v12[0]))
        c1[sp] = dict(
            min_cfu=float(sub.cfu.min()),
            max_cfu=float(sub.cfu.max()),
            day0_mean=float(sub[sub.day == 0].cfu.mean()),
            day12_reps=d12,
            n_detectable_day12=int(sum(x > 1.0 for x in d12)),
            day0_1_auc_frac=fracs,
            survives_all_reps=bool(len(d12) == 3 and all(x >= 0.01 * sub[sub.day == 0].cfu.mean() for x in d12)),
        )

    out = dict(medium=label, n_cultures=int(df.culture.nunique()), c1_monoculture=c1, by_rule={})

    for rule in ("range", "2sd"):
        def _tol(vals):
            vals = np.asarray(vals, float)
            if rule == "range":
                return max(FLOOR, float(vals.max() - vals.min()))
            return max(FLOOR, 2.0 * float(vals.std(ddof=1)))

        mono_auc = {}
        delta_auc = {}
        mono_t = {}
        delta_t = {}
        null_loo_auc = {}
        for sp in SP:
            m = auc[(auc.culture == sp) & (auc.species == sp)].y.values
            mono_auc[sp] = m
            delta_auc[sp] = _tol(m)
            null_loo_auc[sp] = float(max(abs(m[k] - np.delete(m, k).mean()) for k in range(len(m))) / delta_auc[sp])
            mt = df[(df.culture == sp) & (df.species == sp) & (df.day > 0)]
            piv = mt.pivot(index="day", columns="rep", values="logcfu")
            mono_t[sp] = piv
            delta_t[sp] = max(_tol(piv.loc[dd].dropna().values) for dd in piv.index)

        # Pairwise + higher-order coalitions, with exact replicate range / exact resample intervals (fixed delta)
        coal_auc, coal_time = {}, {}
        for cult in CODES.values():
            mem = cult.split("+")
            if len(mem) == 1:
                continue
            for sp in mem:
                C = "+".join(sorted(set(mem) - {sp}))
                key = f"{C}->{sp}"
                # AUC
                yc = auc[(auc.culture == cult) & (auc.species == sp)].y.values
                ma = mono_auc[sp]
                d_a = delta_auc[sp]
                z_pt = float((yc.mean() - ma.mean()) / d_a)
                # Exact replicate bootstrap over all 3^len(yc) * 3^len(ma) resamples of means (holding fixed contract delta)
                bc = np.array([np.mean(c) for c in itertools.product(yc, repeat=len(yc))])
                ba = np.array([np.mean(a) for a in itertools.product(ma, repeat=len(ma))])
                z_res = ((bc[:, None] - ba[None, :]) / d_a).ravel()
                # Also individual co-culture replicate deviations against monoculture mean
                z_reps = [float((x - ma.mean()) / d_a) for x in yc]
                coal_auc[key] = dict(
                    z=z_pt, v=abs(z_pt), z_reps=z_reps,
                    z_boot95=[float(np.quantile(z_res, 0.025)), float(np.quantile(z_res, 0.975))],
                    v_boot95=[float(np.quantile(np.abs(z_res), 0.025)), float(np.quantile(np.abs(z_res), 0.975))],
                )
                # Time-resolved sup_{t>0} |log10 CFU_c - log10 CFU_a| / delta_t
                ct = df[(df.culture == cult) & (df.species == sp) & (df.day > 0)].pivot(index="day", columns="rep", values="logcfu")
                cm = ct.mean(axis=1)
                mm = mono_t[sp].mean(axis=1)
                diff = (cm - mm) / delta_t[sp]
                dmax_day = diff.abs().idxmax()
                z_t = float(diff.loc[dmax_day])
                # Breakdown: co-culture mean CFU < 1% of monoculture mean CFU at any day > 0
                c_cfu = df[(df.culture == cult) & (df.species == sp) & (df.day > 0)].groupby("day").cfu.mean()
                m_cfu = df[(df.culture == sp) & (df.species == sp) & (df.day > 0)].groupby("day").cfu.mean()
                bdown = bool((c_cfu < 0.01 * m_cfu).any())
                # Replicate-level time sup (each co-culture rep against mono mean)
                v_t_reps = [float(((ct[col] - mm).abs().max()) / delta_t[sp]) for col in ct.columns if ct[col].notna().any()]
                coal_time[key] = dict(z=z_t, v=abs(z_t), day_max=float(dmax_day), breakdown=bdown, v_reps=v_t_reps)

        def _summarize(coal):
            comms = [c for c in CODES.values() if c.count("+") >= 2]
            c_rows, r_rows = [], []
            for S in comms:
                mem = S.split("+")
                DS = Dp = Dher = 0.0
                for i in mem:
                    others = sorted(set(mem) - {i})
                    full = coal["+".join(others) + "->" + i]["v"]
                    full_z = coal["+".join(others) + "->" + i]["z"]
                    pairs = {j: coal[f"{j}->{i}"]["v"] for j in others}
                    pairs_z = {j: coal[f"{j}->{i}"]["z"] for j in others}
                    subs = [coal["+".join(sorted(c)) + "->" + i]["v"]
                            for k_ in range(1, len(others) + 1) for c in itertools.combinations(others, k_)]
                    r_rows.append(dict(community=S, receiver=i, v_full=full, z_full=full_z,
                                       max_pair=max(pairs.values()), sum_pair=sum(pairs.values()),
                                       max_subset=max(subs), pairs=pairs, pairs_z=pairs_z,
                                       non_composable=bool(max(pairs.values()) <= 1.0 and full > 1.0),
                                       non_hereditary=bool(full <= 1.0 and max(subs) > 1.0)))
                    DS = max(DS, full); Dp = max(Dp, max(pairs.values())); Dher = max(Dher, max(subs))
                c_rows.append(dict(community=S, N=len(mem), D_S=DS, D_pairs=Dp, D_her=Dher,
                                   non_composable=bool(Dp <= 1.0 and DS > 1.0),
                                   non_hereditary=bool(DS <= 1.0 and Dher > 1.0)))
            return dict(
                n_pos=int(sum(x["z"] > 0 for x in coal.values())),
                n_neg=int(sum(x["z"] < 0 for x in coal.values())),
                communities=c_rows,
                receivers=r_rows,
                n_rec_non_composable=int(sum(r["non_composable"] for r in r_rows)),
                n_rec_pairs_ok=int(sum(r["max_pair"] <= 1.0 for r in r_rows)),
                n_rec_non_hereditary=int(sum(r["non_hereditary"] for r in r_rows)),
                n_rec_full_ok=int(sum(r["v_full"] <= 1.0 for r in r_rows)),
                coalitions=coal,
            )

        out["by_rule"][rule] = dict(
            delta_auc=delta_auc, delta_time=delta_t, null_loo_auc=null_loo_auc,
            auc=_summarize(coal_auc), time_sup=_summarize(coal_time),
        )
    return out


def empirical():
    tm = Timer()
    p_aa = os.path.join(ROOT, "data/E8/piccardi2019/pnas.1906172116.sd03.xlsx")
    p_mwf = os.path.join(ROOT, "data/E8/piccardi2019/pnas.1906172116.sd02.xlsx")
    df_aa = _load_piccardi(p_aa, "Figure S8 A-D", code_col=19)
    df_mwf = _load_piccardi(p_mwf, "Figure 1A-D", code_col=16)
    res_aa = _analyze_medium(df_aa, "AA (March 2018)")
    res_mwf = _analyze_medium(df_mwf, "MWF (December 2018)")
    out = dict(AA=res_aa, MWF=res_mwf, runtime_s=tm())
    save("empirical_piccardi", out, sub="R")
    for med, d in (("AA", res_aa), ("MWF", res_mwf)):
        print(f"=== {med} ===")
        print("  C1 survives_all_reps:", {sp: v["survives_all_reps"] for sp, v in d["c1_monoculture"].items()})
        print("  C1 day0-1 AUC frac:", {sp: [round(x, 3) for x in v["day0_1_auc_frac"]] for sp, v in d["c1_monoculture"].items()})
        r = d["by_rule"]["range"]
        print("  LOO null (range, AUC):", {sp: round(v, 3) for sp, v in r["null_loo_auc"].items()})
        for obs in ("auc", "time_sup"):
            s = r[obs]
            nc = [(x["community"], x["receiver"], round(x["max_pair"], 2), round(x["v_full"], 2)) for x in s["receivers"] if x["non_composable"]]
            nh = [(x["community"], x["receiver"], round(x["max_subset"], 2), round(x["v_full"], 2)) for x in s["receivers"] if x["non_hereditary"]]
            print(f"  [{obs}] pos={s['n_pos']}/28, rec non-comp={s['n_rec_non_composable']}/{s['n_rec_pairs_ok']} {nc} | rec non-her={s['n_rec_non_hereditary']}/{s['n_rec_full_ok']} {nh}")
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["empirical", "twin_fine", "sens_fine", "asymmetry_fine"]
    for w in which:
        globals()[w]()
