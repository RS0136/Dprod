"""E1（Tier 3）: v1 の SBML 受け手に負荷のつまみ u_B を足した積集合マップ。

プロトコル I、単独基準（同じ u_B の単独軌道）、許容幅は同じ u_B の単独定常値の 10%。
破綻述語: 密度が同時刻の単独の 1% 未満、またはモデルが解を失う。
実行: .venv/bin/python experiments/E1_tier3.py → results/E1_tier3/summary.json, table.md
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import brentq

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from dprod.models.sbml import Scenario, SENDER, K_DIL, LAYERS, layer_of, SPECS

OUT = os.path.join(ROOT, "results", "E1_tier3")
os.makedirs(OUT, exist_ok=True)

UA = 0.5 * 16.0 ** (np.arange(9) / 8.0)            # 0.5 … 8、公称 1 を含む
GRID = {
    "yeast": dict(uB=np.linspace(0.8, 1.6, 9), uB0=1.0, leak=0.01, Slo=0.55),
    "ecoli": dict(uB=0.5 * 2.0 ** (np.arange(9) / 4.0), uB0=1.0, leak=0.01, Slo=0.05),
    "lactis": dict(uB=np.linspace(1.0, 1.2, 9), uB0=1.0, leak=0.01, Slo=1e-7),
    "cell": dict(uB=np.linspace(0.0, 100.0, 9), uB0=25.0, leak=0.01, Slo=0.2),
}
AGG = {"env": ["medium"], "inner": ["particle", "molecule_c", "molecule_s", "complex_c", "complex_s"],
       "cell": ["individual"], "pop": ["population"], "phys": LAYERS[1:], "all": LAYERS}


def alone_ss(sc, load, Slo):
    """負荷 load での受け手単独の定常状態（S, 内部状態, b）。存在しなければ None。"""
    cache = {}

    def f(lS):
        x, J, mu = sc.internal_ss(float(np.exp(lS)), load=load, x0=sc.x_star)
        cache[lS] = (x, J)
        return mu - K_DIL
    grid = np.linspace(np.log(sc.Sin), np.log(Slo * sc.S_star), 60)
    lo = hi = None
    prev = None
    for lS in grid:                      # 高い S から下へ。符号が変わる最初の区間を取る
        try:
            v = f(lS)
        except RuntimeError:
            break
        if prev is not None and prev[1] >= 0 and v < 0:
            hi, lo = prev[0], lS
            break
        if prev is None and v < 0:
            return None                   # 給餌濃度でも希釈率に届かない（単独でウォッシュアウト）
        prev = (lS, v)
    if lo is None:
        return None
    lS = brentq(f, lo, hi, xtol=1e-13, rtol=1e-14)
    S = float(np.exp(lS))
    x, J, mu = sc.internal_ss(S, load=load, x0=sc.x_star)
    b = K_DIL * (sc.Sin - S) / (sc.nB_star * J)
    return dict(S=S, x=x, J=J, b=b)


def scores(sc, oc, oa, tol, lc, n):
    """階層別の d。破綻時は pre-collapse 値と lost=True。"""
    upto = lc if lc is not None else n
    d = {L: 0.0 for L in LAYERS}
    for k in oc:
        v = np.abs(oc[k][:upto] - oa[k][:upto]) / tol[k]
        if len(v):
            d[layer_of(k)] = max(d[layer_of(k)], float(np.nanmax(v)))
    return d


def four_layer(M, lost, iA0, iB0):
    """M[iA, iB] のスコア行列から 4 層量。lost のある点は判定値 ∞（有限値は pre-collapse）。"""
    fin = M.copy()
    M0 = fin[iA0, iB0]; MA = fin[:, iB0].max(); MB = fin[iA0, :].max(); MAB = fin.max()
    sv = np.linalg.svd(fin, compute_uv=False)
    ia, ib = np.unravel_index(np.argmax(fin), fin.shape)
    return dict(M0=M0, M_A=MA, M_B=MB, M_AB=MAB, D_A=MA - M0, D_B=MB - M0, D_x=MAB - max(MA, MB),
                xi=(MAB * M0 / (MA * MB)) if (MA * MB > 0 and M0 > 1e-6) else None, rho1=float(sv[0] ** 2 / np.sum(sv ** 2)) if np.sum(sv ** 2) > 0 else None,
                one_over_M0=(1 / M0) if M0 > 1e-6 else None, argmax=[int(ia), int(ib)],
                nu1=float(np.mean((fin <= 1) & ~lost)), frac_lost=float(np.mean(lost)),
                M_AB_strict="inf" if lost.any() else MAB, ofat_pass_joint_fail=bool(MA <= 1 and MB <= 1 and (MAB > 1 or lost.any())))


def run_receiver(key):
    t0 = time.time()
    g = GRID[key]
    sc = Scenario(key)
    eps = sc.eps_for_share(g["leak"]) if key == "cell" else g["leak"]
    uB = [float(v) for v in g["uB"]]
    # C1: 単独定常状態の存在
    al = {v: alone_ss(sc, v, g["Slo"]) for v in uB + [g["uB0"]]}
    ok = [v for v in uB if al[v] is not None]
    a0 = al[g["uB0"]]
    T, n = 6000.0, 601
    # 単独軌道（u_B0 の単独定常から u_B へステップ）と許容幅（u_B の単独定常値の 10%）
    alone, tol, c1 = {}, {}, {}
    for v in ok:
        out, fail = sc.run(dict(S=a0["S"], b=a0["b"], X=SENDER["Xin"], nA=0.0, x=a0["x"]), 1.0, eps, load=v, T=T, n=n)
        alone[v] = (sc.observables(out), out, fail)
        ss, _ = sc.run(dict(S=al[v]["S"], b=al[v]["b"], X=SENDER["Xin"], nA=0.0, x=al[v]["x"]), 1.0, eps, load=v, T=1e-3, n=2)
        tol[v] = {k: 0.1 * abs(float(x[0])) for k, x in sc.observables(ss).items()}
        c1[v] = dict(survives=bool(fail is None and np.nanmin(out["c_b"]) > 0.01 * a0["b"]), S_alone=al[v]["S"] / sc.S_star, b_alone=al[v]["b"] / a0["b"],
                     min_mu_over_k=float(np.nanmin(out["c_mu"]) / K_DIL))
    ok = [v for v in ok if c1[v]["survives"]]
    # 結合平衡（u_A=1, u_B0）
    s1 = sc.sender_ss(1.0, eps, S=a0["S"])
    b_c = (K_DIL * (sc.Sin - a0["S"]) - s1["phi"]) / (sc.nB_star * a0["J"])
    init = dict(S=a0["S"], b=b_c, X=s1["X"], nA=s1["nA"], x=a0["x"])
    chk, _ = sc.run(init, 1.0, eps, load=g["uB0"], T=T, n=n)
    drift = float(max(np.max(np.abs(chk[c] - chk[c][0])) / (abs(chk[c][0]) + 1e-300) for c in [sc.S, "c_b", "c_nA", "c_X"]))
    Ms = {L: np.zeros((len(UA), len(ok))) for L in LAYERS}
    lost = np.zeros((len(UA), len(ok)), bool)
    tloss = np.full((len(UA), len(ok)), np.nan)
    for i, ua in enumerate(UA):
        for j, v in enumerate(ok):
            out, fail = sc.run(init, float(ua), eps, load=v, T=T, n=n)
            oa, outa, _ = alone[v]
            bad = (out["c_b"] < 0.01 * outa["c_b"]) | ~np.isfinite(out["c_b"])
            if fail is not None:
                bad |= out["time"] >= fail
            idx = np.where(bad)[0]
            lc = int(idx[0]) if len(idx) else None
            d = scores(sc, sc.observables(out), oa, tol[v], lc, n)
            for L in LAYERS:
                Ms[L][i, j] = d[L]
            lost[i, j] = lc is not None
            if lc is not None:
                tloss[i, j] = out["time"][lc]
    iA0 = int(np.argmin(np.abs(UA - 1.0))); iB0 = int(np.argmin(np.abs(np.array(ok) - g["uB0"])))
    res = {}
    for name, Ls in {**{L: [L] for L in LAYERS}, **AGG}.items():
        M = np.max([Ms[L] for L in Ls], axis=0)
        res[name] = four_layer(M, lost, iA0, iB0)
        res[name]["map"] = M.tolist()
    return dict(receiver=key, leak=g["leak"], eps_model=eps, load_param=SPECS[key]["load"], load_note=SPECS[key]["load_note"],
                uA=UA.tolist(), uB=ok, uB_declared=uB, uB_excluded_by_C1=[v for v in uB if v not in ok], uA0=1.0, uB0=g["uB0"],
                C1=c1 and {str(k): v for k, v in c1.items()}, baseline_drift=drift, lost=lost.tolist(), t_loss=np.where(np.isnan(tloss), None, tloss).tolist(),
                layers=res, n_runs=len(UA) * len(ok) + 2 * len(ok) + 1, seconds=time.time() - t0)


def main():
    out = {}
    for key in ["yeast", "ecoli", "lactis", "cell"]:
        r = run_receiver(key)
        out[key] = r
        a = r["layers"]
        print(key, f"{r['seconds']:.0f}s", "excluded:", r["uB_excluded_by_C1"], "lost frac", a["all"]["frac_lost"], flush=True)
        for nm in ["env", "inner", "cell", "pop", "all"]:
            q = a[nm]
            print(f"   {nm:6s} M0={q['M0']:.4g} MA={q['M_A']:.4g} MB={q['M_B']:.4g} MAB={q['M_AB']:.4g} Dx={q['D_x']:.4g} xi={q['xi'] and round(q['xi'],4)} rho1={q['rho1'] and round(q['rho1'],4)}")
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else float(o))
    L = ["# E1 Tier 3: v1 の SBML 受け手 + 負荷のつまみ\n",
         "プロトコル I、単独基準、許容幅＝同じ u_B の単独定常値の 10%、9×9 格子（C1 で除外した u_B を除く）。漏れ 0.01（成長細胞は共有 1%）。",
         "破綻のある格子点は判定値 ∞。表の M は pre-collapse の有限値で、破綻割合を併記。\n",
         "| 受け手 | 負荷 u_B | 範囲（公称） | 階層 | M0 | M_A | M_B | M_AB | D_× | ξ | ρ1 | 1/M0 | ν1 | 破綻割合 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.3g}"
    for key, r in out.items():
        for nm in ["env", "inner", "cell", "pop", "all"]:
            q = r["layers"][nm]
            L.append(f"| {key} | {r['load_param']} | {r['uB'][0]:.3g}–{r['uB'][-1]:.3g}（{r['uB0']:g}） | {nm} | {f(q['M0'])} | {f(q['M_A'])} | {f(q['M_B'])} | {f(q['M_AB'])} | {f(q['D_x'])} | {f(q['xi'])} | {f(q['rho1'])} | {f(q['one_over_M0'])} | {f(q['nu1'])} | {f(q['frac_lost'])} |")
    L.append("\n## 負荷のつまみの選択\n")
    for key, r in out.items():
        L.append(f"- {key}: `{r['load_param']}` — {r['load_note']}。宣言範囲 {r['uB_declared'][0]:.3g}–{r['uB_declared'][-1]:.3g}、C1 で除外: {r['uB_excluded_by_C1'] or 'なし'}。")
    open(os.path.join(OUT, "table.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
