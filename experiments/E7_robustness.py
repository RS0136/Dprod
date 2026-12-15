"""E7：頑健性と感度。許容幅の出所、観測量の全数調査、評価期間、Sobol 感度、拡張の着脱、信号クラス、数値。"""
from __future__ import annotations

import sys

import numpy as np

from common import Timer, pmap, save
from dprod import closedform as cf
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.models import tier0
from dprod.models.tier0 import K_DIL, MU0
from dprod.protocols import PHYS, Runner

UA = 2.0 ** np.linspace(-1, 3, 9)
UB = np.linspace(0.0, 0.6, 7)
I0, J0 = 2, 2            # 公称 (1, 0.2)
U0 = (1.0, 0.2)


# ---------------------------------------------------------------- (1) 許容幅の出所
def tol_row(eps, prot, a):
    """生の偏差（max|Δy|）と単独定常値を保存し、3 種の許容幅を後から当てる（追加の実行なし）。"""
    R = Runner(tier0.pm1(eps), nt=1201)
    out = []
    for ub in UB:
        u = np.array([ub, UA[a]])
        r = R.run_I((0, 1), u, np.array([U0[1], U0[0]]), receivers=(0,))[0] if prot == "I" else R.run_II(0, (1,), u)
        out.append({l: (float(v["raw"][0]), float(v["ss"][0])) for l, v in r["levels"].items()})
    return out


def tol_sets(eps):
    """T-conv / T-func / T-cal の許容幅（u_B の関数）。"""
    R = Runner(tier0.pm1(eps), nt=1201)
    sets = {"Tconv": [], "Tfunc": [], "Tcal": []}
    for ub in UB:
        S, N = cf.monod_alone(ub)
        sets["Tconv"].append(dict(env=0.1 * S, cell=0.1 * K_DIL, pop=0.1 * N))
        # 機能由来（v1 補題 1）：Q_B = 成長率 mu(S)、Q_min = k/2。余裕 rho = k/2、傾き s = dmu/dS、m = 1
        slope = MU0 * (1 - ub) * 0.05 / (0.05 + S) ** 2
        sets["Tfunc"].append(dict(env=(K_DIL / 2) / slope, cell=K_DIL / 2, pop=0.1 * N))
        # 曝露較正：環境階層だけ、受け手単独で S を下げて生理階層が 1 に達する変化量
        sets["Tcal"].append(dict(env=R.tcal(0, ub, "R0", levels=("cell", "pop")), cell=0.1 * K_DIL, pop=0.1 * N))
    return sets


def tolerance_sources():
    out = {}
    for eps in (0.002, 0.01):
        sets = tol_sets(eps)
        for prot in ("I", "II"):
            rows = pmap(tol_row, [(eps, prot, a) for a in range(len(UA))])
            for name, ts in sets.items():
                d = {}
                for lev in ("env", "cell", "pop"):
                    s = np.array([[rows[a][b][lev][0] / ts[b][lev] for b in range(len(UB))] for a in range(len(UA))])
                    f = ms.four_layer(s, I0, J0)
                    d[lev] = {k: f[k] for k in ("M0", "MA", "MB", "MAB", "D_x")}
                    d[lev]["nu1"] = float((s <= 1).mean())
                d["verdict_tolerable"] = bool(max(d[l]["MAB"] for l in d) <= 1)
                out[f"eps{eps}_{prot}_{name}"] = d
        out[f"eps{eps}_tolerances"] = {name: [t for t in ts] for name, ts in sets.items()}
    return out


# ---------------------------------------------------------------- (2) 観測量の全数調査（Tier 1）
STATE_NAMES = ["si", "a", "r", "et", "em", "q", "p", "mt", "mm", "mq", "mr", "mp", "ct", "cm", "cq", "cr", "cp"]


def census_job(label, Nin, mech, u):
    m = ha.twin(Nin=Nin, mech=mech)
    R = Runner(m, rtol=1e-8, atol=1e-11, max_chunks=12)
    r = R.run_II(0, (1,), np.array(u), keep=True)
    tr = r["traj"]
    b = m._b(0)
    cand = {}
    # 候補：細胞内の全状態（相対 10%）と宣言した観測量
    for k, nm in enumerate(STATE_NAMES):
        yc = tr[:, 0, b + 2 + k]; ya = tr[:, 1, b + 2 + k]
        if np.abs(ya).max() > 0:
            cand["state:" + nm] = float(np.max(np.abs(yc - ya)) / (0.1 * np.abs(ya[0])))
    decl = {}
    Z = []
    for lev, v in r["levels"].items():
        if "z" in v:
            for k, nm in enumerate(v["names"]):
                decl[f"{lev}:{nm}"] = float(np.max(np.abs(v["z"][:, k])))
                Z.append(v["z"][:, k])
    allv = dict(cand); allv.update(decl)
    order = sorted(allv, key=allv.get, reverse=True)
    Zs = np.stack(Z, axis=1)
    by_level = {lev: float(v["d"]) for lev, v in r["levels"].items()}
    return dict(label=label, ranking=[(k, allv[k]) for k in order], n_candidates=len(allv),
                declared_ranks={k: order.index(k) + 1 for k in decl},
                participation_ratio=ms.participation_ratio(Zs), n_declared=len(decl), by_level=by_level,
                spread_median_to_max=float(np.max(list(allv.values())) / max(1e-300, np.median(list(allv.values())))))


# ---------------------------------------------------------------- (3) 評価期間
def horizon_job(label):
    taus = (5, 10, 20, 40)
    T = 40 * 600.0
    if label == "pm1":
        m = tier0.pm1(0.002); recv, C, u = 0, [1], np.array([0.6, 8.0])
    elif label == "pm1_eps0.01":
        m = tier0.pm1(0.01); recv, C, u = 0, [1], np.array([0.6, 8.0])
    elif label == "relay":
        m = tier0.pm3_relay(); recv, C, u = 0, [1, 2], np.array([0.0, 4.0, 4.0])
    elif label == "detox":
        m = tier0.pm3_detox(); recv, C, u = 0, [1, 2], np.array([0.0, 1.0, 1.0])
    elif label == "pm2":
        m = tier0.pm2(0.66); recv, C, u = 0, [1], np.array([0.5, 0.4])
    R = Runner(m, T=T, nt=4801)
    r = R.run_II(recv, C, u, keep=True)
    t = R.t
    out = dict(label=label, D_of_T={}, tau_breakdown=r["tau"])
    for n in taus:
        sel = t <= n * 600.0 + 1e-9
        d = {lev: float(np.max(np.abs(v["z"][sel]))) for lev, v in r["levels"].items() if "z" in v}
        dens_ratio = float(m.density(r["traj"][sel][-1, 0], recv) / m.density(r["traj"][sel][-1, 1], recv))
        out["D_of_T"][n] = dict(levels=d, D=max(d.values()), breakdown=bool(r["tau"] <= n * 600.0), density_ratio_end=dens_ratio)
    # 長期分類：結合定常が存在し受け手が生存するか（omega 極限）
    Rl = Runner(m, max_chunks=80)
    y, ok = Rl.coupled_eq(tuple([recv] + C), u)
    out["long_term"] = dict(converged=bool(ok), receiver_density_ratio=float(m.density(y, recv) / m.density(Rl.alone_ss(recv, u[recv]), recv)))
    # 最悪点での長期の最大成長率 / 希釈率（結合平衡の環境で、受け手が給餌濃度の基質を得たときの成長率）
    o = m.observe(y[None, :].copy(), u, np.array([1 if j in [recv] + C else 0 for j in range(m.n)]), recv)
    out["long_term"]["mu_over_k_at_eq"] = float(o["cell"][1][0, 0] / K_DIL)
    if label == "relay":
        Tx = y[m.nR + 1]
        mumax = MU0 * 2.0 / (0.05 + 2.0) / (1 + Tx / 0.1)
        out["long_term"]["max_growth_over_k"] = float(mumax / K_DIL)
    return out


# ---------------------------------------------------------------- (4) Sobol 感度
FACTORS = ["k", "Sin", "KB", "YB", "mu0", "eps", "Xin", "V", "KX", "Y", "mA", "T"]
BASE = dict(k=K_DIL, Sin=2.0, KB=0.05, YB=0.5, mu0=MU0, eps=0.002, Xin=20.0, V=20.0, KX=1.0, Y=2.5e-4, mA=2e-4, T=6000.0)


def sobol_eval(x):
    par = dict(zip(FACTORS, x))
    tier0_sender = dict(Xin=par["Xin"], V=par["V"], KX=par["KX"], Y=par["Y"], m=par["mA"])
    p = tier0.make_par(2, 2, 0, k=par["k"])
    p["Rin"][0] = par["Sin"]; p["mu0"][0] = par["mu0"]; p["load"][0] = 1.0; p["ess"][0, 0] = 1
    p["K"][0, 0] = par["KB"]; p["c"][0, 0] = 1 / par["YB"]
    p["Rin"][1] = tier0_sender["Xin"]; p["cap"][1, 1] = tier0_sender["V"]; p["Kp"][1, 1] = tier0_sender["KX"]
    p["Yp"][1, 1] = tier0_sender["Y"]; p["prim"][1, 1] = 1; p["capact"][1] = 1; p["maint"][1] = tier0_sender["m"]
    p["cap"][1, 0] = par["eps"] * tier0_sender["V"]; p["Kp"][1, 0] = par["KB"]
    m = tier0.Tier0Model(p)
    R = Runner(m, T=par["T"], nt=301, rtol=1e-8, atol=1e-11, tau=1 / par["k"])
    uA = (0.5, 1.0, 8.0); uB = (0.0, 0.2, 0.5)
    try:
        if not all(R.alone_ok(0, b) for b in uB) or not all(R.alone_ok(1, a) for a in uA):
            return [np.nan] * 6
        s = {l: np.zeros((3, 3)) for l in ("env", "cell", "pop")}
        for i, a in enumerate(uA):
            for j, b in enumerate(uB):
                r = R.run_I((0, 1), np.array([b, a]), np.array([0.2, 1.0]), receivers=(0,))[0]
                for l in s:
                    s[l][i, j] = min(r["levels"][l]["pre"], 1e3)
        f = {l: ms.four_layer(s[l], 1, 1) for l in s}
        return [np.log10(max(f["env"]["MAB"], 1e-12)), np.log10(max(f["cell"]["MAB"], 1e-12)), np.log10(max(f["pop"]["MAB"], 1e-12)),
                f["pop"]["xi"], f["pop"]["D_x"] / f["pop"]["MAB"], np.log10(max(f["pop"]["M0"], 1e-12))]
    except Exception:
        return [np.nan] * 6


def sobol(nbase=256):
    from SALib.analyze import sobol as sob
    from SALib.sample import sobol as sample
    problem = dict(num_vars=len(FACTORS), names=FACTORS, bounds=[[np.log(2 / 3), np.log(1.5)]] * len(FACTORS))
    X = sample.sample(problem, nbase, calc_second_order=False)
    vals = np.array([[BASE[f] for f in FACTORS]]) * np.exp(X)
    Y = np.array(pmap(sobol_eval, [tuple([v]) for v in vals], batch=8))
    names = ["log10_MAB_env", "log10_MAB_cell", "log10_MAB_pop", "xi_pop", "Dx_over_MAB_pop", "log10_M0_pop"]
    out = dict(n_evals=len(vals), n_runs_approx=len(vals) * 9, n_invalid=int(np.isnan(Y).any(axis=1).sum()), factors=FACTORS)
    for j, nm in enumerate(names):
        y = Y[:, j].copy()
        med = np.nanmedian(y)
        y[np.isnan(y)] = med
        S = sob.analyze(problem, y, calc_second_order=False, print_to_console=False)
        out[nm] = dict(S1=S["S1"], ST=S["ST"], S1_conf=S["S1_conf"], ST_conf=S["ST_conf"],
                       range=[float(np.nanmin(Y[:, j])), float(np.nanmax(Y[:, j]))], median=float(med))
    ref = sobol_eval([BASE[f] for f in FACTORS])
    out["reference"] = dict(zip(names, ref))
    out["ratio_range_MAB_pop"] = [float(10 ** (out["log10_MAB_pop"]["range"][0] - ref[2])), float(10 ** (out["log10_MAB_pop"]["range"][1] - ref[2]))]
    return out


# ---------------------------------------------------------------- (5) 拡張の着脱
def toggles():
    out = {}
    pts = [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (0.6, 0.6)]
    for label, kw in (("liebig", dict(liebig=True)), ("product", dict(liebig=False)), ("liebig+X3", dict(liebig=True, fid=True)),
                      ("liebig_no_sigN", dict(liebig=True, sigN=0.0)), ("liebig_no_spill", None)):
        if kw is None:
            m0 = ha.twin(Nin=480.0); pd = m0.pd; pd["spill"][0] = 0.0
            m = ha.HostAwareModel(pd, names=m0.names)
        else:
            m = ha.twin(Nin=480.0, **kw)
        R = Runner(m, rtol=1e-8, atol=1e-11, max_chunks=12)
        d = {}
        for ua, ub in pts:
            if label == "liebig_no_spill" and (ua, ub) == (0.6, 0.6):
                continue     # 散逸なしの窒素律速は a が発散的に溜まり積分が極端に遅い（散逸項を入れた理由）
            r = R.run_I((0, 1), np.array([ub, ua]), np.array([0.2, 0.2]), receivers=(0,))[0]
            d[f"uA{ua}_uB{ub}"] = dict(D_env=r["D_env"], D_phys=r["D_phys"], levels={l: v["d"] for l, v in r["levels"].items()})
        out[label] = d
    return out


# ---------------------------------------------------------------- (6) 信号クラス（切り替え）
def switch_job(eps, seq, times):
    """活動を [0.5, 8] の両端で切り替える。seq: 各区間の u_A、times: 切り替え時刻（分）。"""
    m = tier0.pm1(eps)
    R = Runner(m, nt=1201)
    u0 = np.array([0.2, 1.0])
    yeq, ok, alone0 = R.coupled_eq((0, 1), u0, with_alone=True)
    Y = np.stack([yeq, alone0[0]])
    MASK = np.array([[1, 1], [1, 0]])
    edges = [0.0] + list(times) + [R.T]
    best = {}
    for k, ua in enumerate(seq):
        t = np.linspace(edges[k], edges[k + 1], max(3, int((edges[k + 1] - edges[k]) / 5) + 1))
        U = np.array([[0.2, ua], [0.2, 0.0]])
        tr = R.integrate(Y, U, MASK, t)
        r = R.score(0, tr[:, 0], U[0], MASK[0], tr[:, 1], 0.2, t=t)
        for l, v in r["levels"].items():
            best[l] = max(best.get(l, 0.0), v["d"])
        Y = tr[-1]
    return best


def signal_class():
    out = {}
    for eps in (0.002,):
        step = {}
        for ua in (0.5, 8.0):
            r = switch_job(eps, [ua], [])
            for l, v in r.items():
                step[l] = max(step.get(l, 0.0), v)
        ts = [150.0, 300.0, 600.0, 1200.0, 2400.0, 3600.0]
        jobs1 = [(eps, s, [t1]) for s in ([0.5, 8.0], [8.0, 0.5]) for t1 in ts]
        jobs2 = [(eps, s, [t1, t2]) for s in ([0.5, 8.0, 0.5], [8.0, 0.5, 8.0]) for i, t1 in enumerate(ts) for t2 in ts[i + 1:]]
        r1 = pmap(switch_job, jobs1); r2 = pmap(switch_job, jobs2)
        one = {l: max(r[l] for r in r1) for l in step}
        two = {l: max(r[l] for r in r2) for l in step}
        out[f"eps{eps}"] = dict(step=step, one_switch=one, two_switches=two,
                                ratio_one={l: one[l] / step[l] for l in step}, ratio_two={l: two[l] / step[l] for l in step},
                                n_runs=len(jobs1) + len(jobs2) + 2)
    return out


# ---------------------------------------------------------------- (7) 数値
def numerics():
    out = {}
    # 積分器と許容誤差
    u = np.array([0.6, 8.0]); u0 = np.array([0.2, 1.0])
    ref = None
    tab = {}
    for meth, rtol in (("odeint", 1e-12), ("odeint", 1e-10), ("odeint", 1e-8), ("Radau", 1e-10), ("BDF", 1e-10), ("LSODA", 1e-10)):
        R = Runner(tier0.pm1(0.002), nt=1201, rtol=rtol, atol=rtol * 1e-3, method=meth)
        if meth != "odeint":
            Rr = Runner(tier0.pm1(0.002), nt=1201)      # 平衡は基準の積分器で
            R._eq = Rr._eq; R._ss = Rr._ss
            Rr.coupled_eq((0, 1), u0, with_alone=True)
        r = R.run_I((0, 1), u, u0, receivers=(0,))[0]
        d = {l: v["d"] for l, v in r["levels"].items()}
        if ref is None:
            ref = d
        tab[f"{meth}_rtol{rtol:g}"] = dict(d=d, rel_diff_vs_ref=max(abs(d[l] - ref[l]) / ref[l] for l in d))
    out["integrators_pm1"] = tab
    # Tier 1：LSODA と BDF
    t1 = {}
    for meth, rtol in (("odeint", 1e-10), ("odeint", 1e-8), ("BDF", 1e-8)):
        R = Runner(ha.twin(Nin=480.0), rtol=rtol, atol=rtol * 1e-3, max_chunks=12, method=meth)
        r = R.run_II(0, (1,), np.array([0.6, 0.6]))
        t1[f"{meth}_rtol{rtol:g}"] = {l: v["d"] for l, v in r["levels"].items()}
    out["integrators_tier1"] = t1
    # 格子の細分
    g = {}
    for n in (5, 9, 17, 33):
        ua = 2.0 ** np.linspace(-1, 3, n); ub = np.linspace(0, 0.6, n)
        R = Runner(tier0.pm1(0.002), nt=601)
        # 公称点は格子に載らない場合があるので M_AB のみ
        best = {}
        for a in ua:
            for b in (ub[0], ub[-1]) if n > 9 else ub:
                r = R.run_I((0, 1), np.array([b, a]), u0, receivers=(0,))[0]
                for l, v in r["levels"].items():
                    best[l] = max(best.get(l, 0.0), v["d"])
        g[n] = best
    out["grid_refinement_MAB"] = g
    # 時間方向：出力点数
    tt = {}
    for nt in (151, 601, 2401, 9601):
        R = Runner(tier0.pm1(0.002), nt=nt)
        r = R.run_I((0, 1), u, u0, receivers=(0,))[0]
        tt[nt] = {l: v["d"] for l, v in r["levels"].items()}
    out["time_resolution"] = tt
    # 構造的ゼロ（A4）：同時積分はビット単位 0、別々の積分は小さな非ゼロ
    from scipy.integrate import solve_ivp
    m = tier0.pm4("XENO")
    z = {}
    for meth in ("odeint", "LSODA", "BDF", "Radau", "DOP853"):
        R = Runner(m, nt=601, method=meth, rtol=1e-10, atol=1e-13)
        Rr = Runner(m, nt=601)
        ua = np.array([0.6, 8.0])
        # 受け手を過渡状態に置く：単独定常（u_B=0.2）から u_B=0.6 へ、同時に送り手が侵入
        Y0 = np.stack([Rr.invasion_init(0, [1], np.array([0.2, 8.0]), 1.0), Rr.alone_ss(0, 0.2)])
        U = np.array([[0.6, 8.0], [0.6, 0.0]]); MASK = np.array([[1, 1], [1, 0]])
        tr = R.integrate(Y0, U, MASK, R.t)
        tol, _ = Rr.tol(0, 0.6)
        sim = max(np.max(np.abs(tr[:, 0, 0] - tr[:, 1, 0])) / tol["env"][0], np.max(np.abs(tr[:, 0, 2] - tr[:, 1, 2])) / tol["pop"][0])
        a = R.integrate(Y0[:1], U[:1], MASK[:1], R.t)[:, 0]
        b = R.integrate(Y0[1:], U[1:], MASK[1:], R.t)[:, 0]
        sep = max(np.max(np.abs(a[:, 0] - b[:, 0])) / tol["env"][0], np.max(np.abs(a[:, 2] - b[:, 2])) / tol["pop"][0])
        z[meth] = dict(simultaneous=float(sim), separate=float(sep))
    out["structural_zero"] = z
    return out


def main():
    tm = Timer()
    which = sys.argv[1:] or ["tol", "census", "horizon", "sobol", "toggles", "signal", "numerics"]
    res = {}
    if "tol" in which:
        res["tolerance_sources"] = tolerance_sources(); save("tolerance_sources", res["tolerance_sources"], sub="E7")
        for k, v in res["tolerance_sources"].items():
            if "tolerances" not in k:
                print(k, {l: float('%.3g' % v[l]["MAB"]) for l in ("env", "cell", "pop")}, v["verdict_tolerable"], flush=True)
    if "census" in which:
        jobs = [("twin480_joint", 480.0, None, [0.6, 0.6]), ("twin480_ofat", 480.0, None, [0.2, 0.6]), ("INHIB", 1e9, "INHIB", [0.2, 0.6]),
                ("ANALOG", 1e9, "ANALOG", [0.2, 0.6]), ("KILL", 1e9, "KILL", [0.2, 0.6]), ("LEAK", 1e9, "LEAK", [0.2, 0.6])]
        res["census"] = pmap(census_job, jobs, batch=1); save("census", res["census"], sub="E7")
        for c in res["census"]:
            print(c["label"], "PR", round(c["participation_ratio"], 2), "top", c["ranking"][:3], "spread", float('%.3g' % c["spread_median_to_max"]), flush=True)
    if "horizon" in which:
        res["horizon"] = pmap(horizon_job, ["pm1", "pm1_eps0.01", "relay", "detox", "pm2"], batch=1); save("horizon", res["horizon"], sub="E7")
        for h in res["horizon"]:
            print(h["label"], {n: (float('%.4g' % v["D"]), v["breakdown"], float('%.3g' % v["density_ratio_end"])) for n, v in h["D_of_T"].items()}, h["long_term"], flush=True)
    if "sobol" in which:
        res["sobol"] = sobol(); save("sobol", res["sobol"], sub="E7")
        s = res["sobol"]
        print("sobol", s["n_evals"], s["n_invalid"], {f: float('%.2f' % x) for f, x in zip(FACTORS, s["log10_MAB_pop"]["ST"])}, s["ratio_range_MAB_pop"], tm(), flush=True)
    if "toggles" in which:
        res["toggles"] = toggles(); save("toggles", res["toggles"], sub="E7")
        for k, v in res["toggles"].items():
            print(k, {q: (float('%.3g' % x["D_env"]), float('%.3g' % x["D_phys"])) for q, x in v.items()}, flush=True)
    if "signal" in which:
        res["signal_class"] = signal_class(); save("signal_class", res["signal_class"], sub="E7")
        print(res["signal_class"], flush=True)
    if "numerics" in which:
        res["numerics"] = numerics(); save("numerics", res["numerics"], sub="E7")
        print(res["numerics"], flush=True)
    print("done", tm())


if __name__ == "__main__":
    main()
