"""事後の追加解析（結果は results/R/ に置く。登録した 22 検定の判定には使わない）。

  twin     鏡像ツインの 13×13 格子を律速則 2 種 × 供給 3 水準 × プロトコル 2 種で。観測量ごと
           （成長率・密度・モジュール出力・内部変数）の層の値、平衡の収束フラグ
  sens     外来タンパク質の追加窒素需要 sigma_N と散逸項 s0 の感度（4 点）
  h2b      曝露較正した D_env を「生理階層が 1 に達する境界」で評価（Tier 0 / Tier 1、律速則 2 種）
  comm     無作為群集：生成規則の変更と、新しい乱数種での予算認証の集合外検定
  t0mech   Tier 0 の機構ライブラリからの抽出（別モデルで生成したデータに対する分類の評価用）
  sobol    全点が有効になる範囲での Sobol 感度
  turbido  タービドスタット（設定密度を単独ケモスタット密度の 0.5 倍に）

使い方：python R_review.py twin sens h2b ...
"""
from __future__ import annotations

import sys

import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.models import tier0
from dprod.models.tier0 import K_DIL, MU0
from dprod.protocols import PHYS, Runner

RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)
UG = np.round(np.linspace(0.0, 0.6, 13), 10)
I0 = 4
U0 = np.array([0.2, 0.2])


def _obs(R, r):
    """観測量ごとの sup_t |z|（破綻前）。"""
    tau = r["tau"]
    sel = R.t < tau if np.isfinite(tau) else slice(None)
    out = {}
    for lev, v in r["levels"].items():
        z = np.abs(v["z"][sel])
        for k, nm in enumerate(v["names"]):
            out[f"{lev}:{nm}"] = float(z[:, k].max()) if z.size else 0.0
    return out


# ---------------------------------------------------------------- twin
def twin_row(Nin, liebig, prot, a):
    m = ha.twin(Nin=Nin, liebig=liebig)
    m.protect_p = True                      # モジュール出力（異種タンパク質）を細胞階層の観測量に入れる
    R = Runner(m, **RK)
    out = []
    for ub in UG:
        u = np.array([ub, UG[a]])
        if prot == "I":
            r = R.run_I((0, 1), u, U0, receivers=(0,), keep=True)[0]
            conv = bool(r["eq_converged"])
        else:
            r = R.run_II(0, (1,), u, keep=True)
            conv = None
        ss = {f"{lev}:{nm}": float(v["ss"][k]) for lev, v in r["levels"].items() for k, nm in enumerate(v["names"])}
        out.append(dict(obs=_obs(R, r), tau=r["tau"], conv=conv, ss=ss,
                        alone_ok=bool(R.alone_ok(0, ub) and R.alone_ok(1, UG[a]))))
    return out


def twin():
    res = {}
    cfgs = [(Nin, lb, prot) for lb in (True, False) for Nin in (600.0, 520.0, 480.0) for prot in ("I", "II")]
    rows = pmap(twin_row, [(c[0], c[1], c[2], a) for c in cfgs for a in range(len(UG))], batch=1)
    k = 0
    for Nin, lb, prot in cfgs:
        rr = rows[k:k + len(UG)]; k += len(UG)
        keys = list(rr[0][0]["obs"].keys())
        d = dict(Nin=Nin, rule="liebig" if lb else "product", protocol=prot, obs={})
        G = {key: np.array([[rr[a][b]["obs"][key] for b in range(len(UG))] for a in range(len(UG))]) for key in keys}
        if "cell:p" in G:
            G["cell:p"][:, 0] = 0.0          # 受け手の誘導が 0 の列ではモジュール出力が存在しない（単独値 0、相対許容幅なし）
        G["phys_no_p"] = np.maximum.reduce([G[key] for key in keys if key.split(":")[0] in PHYS and key != "cell:p"])
        G["internal"] = np.maximum.reduce([G[key] for key in keys if key.split(":")[0] in ("info", "met", "reg")])
        for key, s in G.items():
            f = ms.four_layer(s, I0, I0)
            ia, ib = np.unravel_index(int(np.argmax(s)), s.shape)
            d["obs"][key] = dict(M0=f["M0"], MA=f["MA"], MB=f["MB"], MAB=f["MAB"], argmax=[float(UG[ia]), float(UG[ib])],
                                 n_gt1=int((s > 1).sum()), interior=bool(0 < ia < len(UG) - 1 or 0 < ib < len(UG) - 1))
        d["n_points"] = len(UG) ** 2
        d["n_breakdown"] = int(sum(np.isfinite(rr[a][b]["tau"]) for a in range(len(UG)) for b in range(len(UG))))
        d["n_eq_unconverged"] = None if prot == "II" else int(sum(not rr[a][b]["conv"] for a in range(len(UG)) for b in range(len(UG))))
        d["n_alone_unconverged"] = int(sum(not rr[a][b]["alone_ok"] for a in range(len(UG)) for b in range(len(UG))))
        d["alone_ss_by_uB"] = {key: [rr[0][b]["ss"][key] for b in range(len(UG))] for key in ("met:Echarge", "cell:lam", "cell:p", "pop:n", "env:Nsh")}
        G["external"] = np.maximum.reduce([G["cell:lam"], G["pop:n"], G["cell:p"]])
        fe = ms.four_layer(G["external"], I0, I0)
        d["obs"]["external"] = dict(M0=fe["M0"], MA=fe["MA"], MB=fe["MB"], MAB=fe["MAB"], n_gt1=int((G["external"] > 1).sum()))
        d["grids"] = {key: G[key] for key in ("cell:lam", "pop:n", "cell:p", "internal", "external", "env:Nsh")}
        d["pareto"] = {key: [dict(uA=[UG[a0], UG[a1]], uB=[UG[b0], UG[b1]]) for a0, a1, b0, b1 in ms.pareto_boxes(G[key], I0, I0)]
                       for key in ("cell:lam", "internal", "external")}
        res[f"Nin{Nin:g}_{d['rule']}_{prot}"] = d
        print(Nin, d["rule"], prot, {key: [float("%.3g" % d["obs"][key][q]) for q in ("M0", "MA", "MB", "MAB")]
                                     for key in ("cell:lam", "pop:n", "cell:p", "internal", "env:Nsh")},
              "unconv", d["n_eq_unconverged"], d["n_alone_unconverged"], flush=True)
    res["grid"] = dict(u=UG, nominal=U0)
    return res


# ---------------------------------------------------------------- sens
PTS = [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (0.6, 0.6)]


def sens_job(label, Nin, liebig, sigN, spill0):
    m = ha.twin(Nin=Nin, liebig=liebig, sigN=sigN)
    if spill0 != 100.0:
        pd = m.pd; pd["spill"][0] = spill0
        m = ha.HostAwareModel(pd, names=m.names)
    m.protect_p = True
    R = Runner(m, **RK)
    d = dict(label=label, Nin=Nin, rule="liebig" if liebig else "product", sigN=sigN, spill0=spill0, pts={})
    for ua, ub in PTS:
        if spill0 == 0.0 and (ua, ub) == (0.6, 0.6):
            continue
        r = R.run_I((0, 1), np.array([ub, ua]), U0, receivers=(0,), keep=True)[0]
        o = _obs(R, r)
        d["pts"][f"uA{ua}_uB{ub}"] = dict(obs=o, D_phys=r["D_phys"], conv=bool(r["eq_converged"]),
                                         internal=max(v for k, v in o.items() if k.split(":")[0] in ("info", "met", "reg")))
    return d


def sens():
    jobs = []
    for lb in (True, False):
        for sg in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
            jobs.append((f"sigN{sg}", 480.0, lb, sg, 100.0))
    for sg in (0.5, 1.0, 2.0, 3.0, 4.0):                  # 供給を振る：sigma_N ごとに「片側は通り同時は通らない」供給があるか
        for Nin in (330.0, 360.0, 390.0, 420.0, 450.0, 520.0, 560.0):
            jobs.append((f"scan_sigN{sg}", Nin, True, sg, 100.0))
    for s0 in (10.0, 30.0, 300.0, 1000.0):
        jobs.append((f"spill{s0}", 480.0, True, 3.0, s0))
    out = pmap(sens_job, jobs, batch=1)
    for d in out:
        print(d["label"], d["Nin"], d["rule"], {k: (float("%.3g" % v["obs"]["cell:lam"]), float("%.3g" % v["obs"]["pop:n"]),
                                                    float("%.3g" % v["obs"]["cell:p"]), float("%.3g" % v["internal"])) for k, v in d["pts"].items()}, flush=True)
    return out


# ---------------------------------------------------------------- h2b
def _bis(f, lo, hi, tol):
    flo, fhi = f(lo), f(hi)
    if flo:
        return None, "already_outside_at_lower_end"
    if not fhi:
        return None, "no_boundary"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo, hi), "ok"


def h2b_job(tier, Nin, liebig, ub):
    if tier == 1:
        R = Runner(ha.twin(Nin=Nin, liebig=liebig), **RK)
        u0, name, hi, tol, nit = U0, "Nsh", 0.6, 2e-3, 14
    else:
        R = Runner(tier0.pm2(Nin, liebig=liebig), nt=301)
        u0, name, hi, tol, nit = np.array([0.1, 0.1]), "R2", 0.5, 1e-4, 22
    run = lambda ua: R.run_I((0, 1), np.array([ub, ua]), u0, receivers=(0,))[0]
    out = dict(tier=tier, Nin=Nin, rule="liebig" if liebig else "product", uB=ub)
    br, status = _bis(lambda ua: run(ua)["D_phys"] > 1, 0.0, hi, tol)
    out["status"] = status
    tc = R.tcal(0, ub, name, nit=nit)
    out["tcal"] = tc

    def cal(ua):
        r = run(ua)
        raw = dict(zip(r["levels"]["env"]["names"], r["levels"]["env"]["raw"]))[name]
        return dict(uA=ua, D_phys=r["D_phys"], Denv_cal=float(raw / tc) if np.isfinite(tc) and tc > 0 else None,
                    Denv_conv=r["levels"]["env"]["d"])
    if br is not None:
        out["inside"] = cal(br[0]); out["outside"] = cal(br[1])
    else:
        out["end"] = cal(hi if status == "no_boundary" else 0.0)
    return out


def h2b():
    jobs = [(0, Nin, lb, ub) for lb in (True, False) for Nin in (0.66, 0.70, 0.74) for ub in (0.1, 0.3, 0.5)]
    jobs += [(1, Nin, True, ub) for Nin in (480.0, 455.0) for ub in (0.2, 0.4, 0.6)]
    jobs += [(1, Nin, False, ub) for Nin in (520.0, 480.0) for ub in (0.0, 0.2, 0.4)]
    out = pmap(h2b_job, jobs, batch=1)
    for d in out:
        print(d["tier"], d["Nin"], d["rule"], d["uB"], d["status"], d.get("inside"), d.get("outside"), d.get("end"), flush=True)
    return out


# ---------------------------------------------------------------- comm
RULES = {
    "original_new_seeds": (None, {2: 300, 3: 300, 4: 300, 5: 200, 6: 60}),
    # 変換産物を一次産物と同じ規則に（感受性 0.10、K_I 10〜300）
    "conv_matched": (dict(conv_sens=0.10, conv_KI=(10.0, 300.0)), {3: 200, 4: 200, 5: 150}),
    # 頻度だけ下げる／強さだけ下げる
    "conv_freq_only": (dict(conv_sens=0.10), {3: 200, 4: 200, 5: 150}),
    "conv_strength_only": (dict(conv_KI=(10.0, 300.0)), {3: 200, 4: 200, 5: 150}),
    # 変換なし
    "no_conversion": (dict(conv=0.0), {3: 200, 4: 200, 5: 150}),
}
SEED0 = 100_000


def comm(which=None):
    import E4_multibody as E4
    res = {}
    for name, (rule, ncomm) in RULES.items():
        if which and name not in which:
            continue
        agg = {}
        for N, nc in ncomm.items():
            rows = pmap(E4.community_job, [(N, SEED0 + s, rule) for s in range(nc)], batch=1)
            a = E4.aggregate(rows, N)
            # 認証された受け手の実際の偏差の最大（余裕）
            agg[N] = a
            print(name, N, "I_full", a["I_full"]["n_pairs_ok"], a["I_full"]["P_full_gt1_given_pairs_ok"][0],
                  "I_phys", a["I_phys"]["n_pairs_ok"], a["I_phys"]["P_full_gt1_given_pairs_ok"][0],
                  "budget I", {k: (v["n_certified"], v["false_safe"], v["max_actual_when_certified"]) for k, v in a["budget_I"].items() if isinstance(v, dict)},
                  "II", {k: (v["n_certified"], v["false_safe"], v["max_actual_when_certified"]) for k, v in a["budget_II"].items() if isinstance(v, dict)},
                  a["failure_classes"], flush=True)
            save(f"comm_{name}_N{N}", dict(aggregate=a, rows=[{k: v for k, v in r.items() if k != "v_I_full"} for r in rows]), sub="R")
        res[name] = dict(rule=rule, seed0=SEED0, aggregate=agg)
        save("comm_" + name, res[name], sub="R")
    return res


# ---------------------------------------------------------------- t0mech
T0MECH = ("XENO", "COMP", "INHIB", "KILL", "FEED")


def t0mech_job(mech, seed):
    rng = np.random.default_rng(50_000 + 1000 * T0MECH.index(mech) + seed)
    f = lambda: float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))
    s, sens_ = f(), f()
    kw = {}
    if mech == "COMP":
        kw = dict(eps=0.01 * s)
    elif mech == "INHIB":
        kw = dict(yT=0.0103 * s, KI=0.1 * sens_)
    elif mech == "KILL":
        kw = dict(kill=0.3 * s)
    elif mech == "FEED":
        kw = dict(feed=0.02 * s)
    m = tier0.pm4(mech, **kw)
    R = Runner(m, nt=601)
    u0 = np.array([0.2, 1.0]); uh = np.array([0.2, 2.0])
    r0 = R.run_I((0, 1), u0, u0, receivers=(0,))[0]
    r1 = R.run_I((0, 1), uh, u0, receivers=(0,))[0]
    r2 = R.run_II(0, (1,), uh)
    prof = {}
    ren = {"R0": "C0", "mu": "lam", "N": "n"}
    for nm, r in (("static", r0), ("step", r1), ("inv", r2)):
        for l, v in r["levels"].items():
            for k, name in enumerate(v["names"]):
                if name in ren:
                    prof[f"{nm}:{l}:{ren[name]}:zT"] = float(v["zT"][k])
                    prof[f"{nm}:{l}:{ren[name]}:zext"] = float(v["zext"][k])
        prof[f"{nm}:tau"] = r["tau"]
    return dict(mech=mech, seed=seed, profile=prof)


def t0mech(n=200):
    return pmap(t0mech_job, [(mech, s) for mech in T0MECH for s in range(n)], batch=4)


# ---------------------------------------------------------------- sobol
FACTORS = ["k", "Sin", "KB", "YB", "mu0", "eps", "Xin", "V", "KX", "Y", "mA", "T"]
BASE = dict(k=K_DIL, Sin=2.0, KB=0.05, YB=0.5, mu0=MU0, eps=0.002, Xin=20.0, V=20.0, KX=1.0, Y=2.5e-4, mA=2e-4, T=6000.0)
SOB_UA = (1.0, 8.0 ** 0.5, 8.0)       # 送り手の範囲の下端を公称値に上げる（どの標本でも送り手が単独で維持できるように）
SOB_UB = (0.0, 0.2, 0.5)


def sobol_eval(x):
    par = dict(zip(FACTORS, x))
    p = tier0.make_par(2, 2, 0, k=par["k"])
    p["Rin"][0] = par["Sin"]; p["mu0"][0] = par["mu0"]; p["load"][0] = 1.0; p["ess"][0, 0] = 1
    p["K"][0, 0] = par["KB"]; p["c"][0, 0] = 1 / par["YB"]
    p["Rin"][1] = par["Xin"]; p["cap"][1, 1] = par["V"]; p["Kp"][1, 1] = par["KX"]
    p["Yp"][1, 1] = par["Y"]; p["prim"][1, 1] = 1; p["capact"][1] = 1; p["maint"][1] = par["mA"]
    p["cap"][1, 0] = par["eps"] * par["V"]; p["Kp"][1, 0] = par["KB"]
    m = tier0.Tier0Model(p)
    R = Runner(m, T=par["T"], nt=301, rtol=1e-8, atol=1e-11, tau=1 / par["k"])
    try:
        if not all(R.alone_ok(0, b) for b in SOB_UB) or not all(R.alone_ok(1, a) for a in SOB_UA):
            return [np.nan] * 4
        s = {l: np.zeros((3, 3)) for l in ("env", "cell", "pop")}
        for i, a in enumerate(SOB_UA):
            for j, b in enumerate(SOB_UB):
                r = R.run_I((0, 1), np.array([b, a]), np.array([0.2, 1.0]), receivers=(0,))[0]
                for l in s:
                    s[l][i, j] = min(r["levels"][l]["pre"], 1e3)
        f = {l: ms.four_layer(s[l], 0, 1) for l in s}
        return [np.log10(max(f["env"]["MAB"], 1e-12)), np.log10(max(f["cell"]["MAB"], 1e-12)),
                np.log10(max(f["pop"]["MAB"], 1e-12)), np.log10(max(f["pop"]["M0"], 1e-12))]
    except Exception:
        return [np.nan] * 4


def sobol(nbase=256, lo=0.8):
    from SALib.analyze import sobol as sob
    from SALib.sample import sobol as sample
    problem = dict(num_vars=len(FACTORS), names=FACTORS, bounds=[[np.log(lo), np.log(1 / lo)]] * len(FACTORS))
    X = sample.sample(problem, nbase, calc_second_order=False)
    vals = np.array([[BASE[f] for f in FACTORS]]) * np.exp(X)
    Y = np.array(pmap(sobol_eval, [tuple([v]) for v in vals], batch=8))
    names = ["log10_MAB_env", "log10_MAB_cell", "log10_MAB_pop", "log10_M0_pop"]
    out = dict(n_evals=len(vals), n_invalid=int(np.isnan(Y).any(axis=1).sum()), factors=FACTORS, range=[lo, 1 / lo],
               uA=SOB_UA, uB=SOB_UB)
    if out["n_invalid"] == 0:
        for j, nm in enumerate(names):
            S = sob.analyze(problem, Y[:, j], calc_second_order=False, print_to_console=False, seed=0)
            out[nm] = dict(S1=S["S1"], ST=S["ST"], S1_conf=S["S1_conf"], ST_conf=S["ST_conf"],
                           range=[float(Y[:, j].min()), float(Y[:, j].max())])
        ref = sobol_eval([BASE[f] for f in FACTORS])
        out["reference"] = dict(zip(names, ref))
        out["ratio_range_MAB_pop"] = [float(10 ** (out["log10_MAB_pop"]["range"][0] - ref[2])), float(10 ** (out["log10_MAB_pop"]["range"][1] - ref[2]))]
    return out


# ---------------------------------------------------------------- turbido
def turbido(eps=0.01, frac=0.5):
    """受け手の密度を単独ケモスタット密度の frac 倍に保つタービドスタット（PM1）。

    元の E2 では設定密度が単独ケモスタット密度そのもので、送り手の取り分だけ基質が足りず培養が止まっていた。"""
    out = {}
    m0 = tier0.pm1(eps)
    Rc = Runner(m0, nt=601)
    Nset = frac * Rc.m.density(Rc.alone_ss(0, 0.2), 0)
    NA = tier0.xeno_density()
    pd = tier0.pm1(eps).pd; pd["acid"][4] = 1.0; pd["acid"][5] = 0.0
    mt = tier0.Tier0Model(pd, names=m0.names, seed=np.array([Nset, NA]))
    Rt = Runner(mt, nt=601)
    u0 = np.array([0.2, 1.0])
    for ua in (0.5, 1.0, 2.0, 4.0, 8.0):
        res = Rt.run_I((0, 1), np.array([0.2, ua]), u0, receivers=(0,), keep=True)
        r = res[0]
        tr = res["traj"]
        out[str(ua)] = dict(zT={l: float(v["zT"][0]) for l, v in r["levels"].items()}, d={l: float(v["d"]) for l, v in r["levels"].items()},
                            eq_converged=bool(r["eq_converged"]), sender_density_end=float(tr[-1, 0, mt.nR + mt.nQ + 1]),
                            S_end=[float(tr[-1, 0, 0]), float(tr[-1, 1, 0])],
                            mu_end=[float(x) for x in (mt.observe(tr[-1:, 0], np.array([0.2, ua]), np.array([1, 1]), 0)["cell"][1][0, 0],
                                                       mt.observe(tr[-1:, 1], np.array([0.2, 0.0]), np.array([1, 0]), 0)["cell"][1][0, 0])])
    out["Nset"] = float(Nset); out["frac"] = frac
    return out


def main():
    tm = Timer()
    which = sys.argv[1:]
    for w in which:
        if w == "twin":
            save("twin", twin(), sub="R")
        elif w == "sens":
            save("sens", sens(), sub="R")
        elif w == "h2b":
            save("h2b", h2b(), sub="R")
        elif w == "comm":
            comm()
        elif w.startswith("comm:"):
            comm(w.split(":")[1].split(","))
        elif w == "t0mech":
            save("t0mech", t0mech(), sub="R")
        elif w == "sobol":
            r = sobol(); save("sobol", r, sub="R")
            print("sobol invalid", r["n_invalid"], {f: (float("%.2f" % a), float("%.2f" % b)) for f, a, b in zip(FACTORS, r.get("log10_MAB_pop", {}).get("ST", []), r.get("log10_MAB_pop", {}).get("ST_conf", []))}, r.get("ratio_range_MAB_pop"), flush=True)
        elif w == "turbido":
            r = turbido(); save("turbido", r, sub="R"); print(r, flush=True)
        print(w, "done", tm(), flush=True)


if __name__ == "__main__":
    main()
