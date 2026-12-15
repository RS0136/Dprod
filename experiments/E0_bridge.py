"""E0: v1 の 19 参照シナリオの再現と、単独基準（v2）への橋渡し。

実行: .venv/bin/python experiments/E0_bridge.py   → results/E0/summary.json, table.md, figures/fig2_bridge.png
"""
import json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from dprod.models.sbml import Scenario, SENDER, K_DIL, STEPS, LAYERS, layer_of, loss_index, T_END, N_OUT

OUT = os.path.join(ROOT, "results", "E0")
os.makedirs(OUT, exist_ok=True)

LEAKS = {"yeast": [0, 0.001, 0.01, 0.1, 0.3], "ecoli": [0, 0.001, 0.01, 0.1, 0.3],
         "lactis": [0, 0.001, 0.01, 0.1, 0.3], "cell": [0, 0.001, 0.01, 0.1]}
# v1 表 4 の公表値（† は喪失を含む）
V1 = {
    "yeast": dict(D=[0, 0.13, 1.24, 8.95, 17.1], Drem=[0, 0.018, 0.186, 2.72, 47], ratio=[1, 0.999, 0.989, 0.871, 0.306],
                  lost=[[], [], [], [8], [2, 4, 8]]),
    "ecoli": dict(D=[0, 1.74, 7.88, 10.5, 17.9], Drem=[0, 0.27, 2.8, 29.8, 72.3], ratio=[1, 0.999, 0.987, 0.871, 0.603],
                  lost=[[], [], [], [], [8]]),
    "lactis": dict(D=[0, 0.11, 1.35, 9.74, 17.9], Drem=[0, 0.015, 0.154, 2.07, 22.4], ratio=[1, 1, 0.997, 0.965, 0.648],
                   lost=[[], [], [], [], []]),
    "cell": dict(D=[0, 0.0723, 0.73, 7.77], Drem=[0, 0.01, 0.101, 1.11], ratio=[1, 0.999, 0.99, 0.9], lost=[[], [], [], []]),
}
V1_G = {"yeast": 18.0, "ecoli": 270.0, "lactis": 15.0, "cell": 10.0}


def sender_alone_density(sc, u, eps):
    """送り手だけの容器（供給一致: 同じ流入培地）の定常密度。"""
    w = sc.sp["grow_on_leak"]
    V, K, Y, mA, Xin = SENDER["V"], SENDER["K"], SENDER["Y"], SENDER["mA"], SENDER["Xin"]

    def f(t, y):
        S, X, nA = y
        qS = eps * u * V * S / (sc.KS + S)
        qX = u * V * X / (K + X)
        return [K_DIL * (sc.Sin - S) - nA * qS, K_DIL * (Xin - X) - nA * qX, (Y * (qX + w * qS) - mA - K_DIL) * nA]
    s0 = sc.sender_ss(u, 0.0)
    if s0 is None:
        return 0.0
    y = [sc.Sin, s0["X"], s0["nA"]]
    sol = solve_ivp(f, [0, 3e5], y, method="LSODA", rtol=1e-11, atol=1e-14)
    return float(sol.y[2, -1])


def dev(obs, ref, tol, upto):
    """各観測量の sup_{t<upto} |obs-ref|/tol。ref はスカラーまたは配列。"""
    d = {}
    for k in obs:
        r = ref[k]
        x = np.abs(obs[k][:upto] - (r[:upto] if np.ndim(r) else r)) / tol[k]
        d[k] = float(np.nanmax(x)) if len(x) else 0.0
    return d


def by_layer(dlist):
    """観測量ごとの dict のリスト → 階層ごとの最大値。"""
    out = {L: 0.0 for L in LAYERS}
    for d in dlist:
        for k, v in d.items():
            out[layer_of(k)] = max(out[layer_of(k)], v)
    return out


def run_scenario(sc, eps, leak):
    key = sc.key
    s1 = sc.sender_ss(1.0, eps)
    base_init = dict(S=sc.S_star, b=1.0 - s1["phi"] / (sc.nB_star * sc.J_star), X=s1["X"], nA=s1["nA"], x=sc.x_star)
    base, _ = sc.run(base_init, 1.0, eps)
    ob = sc.observables(base)
    drift = max(float(np.max(np.abs(v - v[0])) / (abs(v[0]) + 1e-300)) for v in ob.values())
    # 受け手単独（供給一致: X は消費されず Xin）
    alone, _ = sc.run(dict(S=sc.S_star, b=1.0, X=SENDER["Xin"], nA=0.0, x=sc.x_star), 1.0, eps)
    oa = sc.observables(alone)
    ya = {k: float(v[0]) for k, v in oa.items()}
    alone_drift = max(float(np.max(np.abs(v - v[0])) / (abs(v[0]) + 1e-300)) for v in oa.values())
    # 許容幅
    tol_v1 = {k: (0.5 if k == "individual" else 0.1) * abs(v[0]) for k, v in ob.items()}      # v1 参照評価（結合ベースライン）
    tol_al = {k: 0.1 * abs(v) for k, v in ya.items()}                                           # 単独定常値の 10%
    n = len(base["time"])
    # ステップ
    steps = {}
    QA0 = base["c_nA"][0] * 1.0 * SENDER["V"] * base["c_X"][0] / (SENDER["K"] + base["c_X"][0])
    for u in (0.25,) + STEPS:
        out, fail = sc.run(base_init, u, eps)
        QA = out["c_nA"][-1] * u * SENDER["V"] * out["c_X"][-1] / (SENDER["K"] + out["c_X"][-1])
        adm = bool(np.isfinite(QA) and QA >= 0.5 * QA0) or (fail is not None and u != 0.25)
        li = loss_index(sc, out, fail)
        steps[u] = dict(out=out, obs=sc.observables(out), loss=li, admissible=adm, fail=fail)
    adm_steps = [u for u in STEPS if steps[u]["admissible"]]
    # v1 の D（結合ベースライン基準、admissible なステップ、喪失まで）
    d_v1_steps = {u: dev(steps[u]["obs"], ob, tol_v1, steps[u]["loss"] if steps[u]["loss"] is not None else n) for u in adm_steps}
    Dv1_layer = by_layer(list(d_v1_steps.values()))
    Dv1 = max(Dv1_layer.values())
    att = max(((v, k, u) for u, d in d_v1_steps.items() for k, v in d.items()), default=(0, "-", 0))
    lost_at = [u for u in adm_steps if steps[u]["loss"] is not None]
    D_step = {str(u): max(d.values()) for u, d in d_v1_steps.items()}
    # 送り手の除去
    rem_init = dict(base_init); rem_init["nA"] = 0.0
    rem, rfail = sc.run(rem_init, 1.0, eps)
    d_rem = dev(sc.observables(rem), ob, tol_v1, n)
    Drem_layer = by_layer([d_rem]); Drem = max(Drem_layer.values())
    # v2: 単独基準、プロトコル I
    v2 = {}
    for name, tol in (("same_tol", tol_v1), ("alone10", tol_al)):
        m0 = dev(ob, ya, tol, n)
        ma_list = [m0] + [dev(steps[u]["obs"], ya, tol, steps[u]["loss"] if steps[u]["loss"] is not None else n) for u in adm_steps]
        M0_l, MA_l = by_layer([m0]), by_layer(ma_list)
        # 同じ許容幅での v1 の D（alone10 版では成長率も 10% なので v1 側も同じ許容幅で読み直す）
        dv = by_layer([dev(steps[u]["obs"], ob, tol, steps[u]["loss"] if steps[u]["loss"] is not None else n) for u in adm_steps])
        dr = by_layer([dev(sc.observables(rem), ob, tol, n)])
        bridge = {L: bool(dv[L] - 2 * M0_l[L] - 1e-9 <= MA_l[L] - M0_l[L] <= dv[L] + 1e-9) for L in LAYERS}
        v2[name] = dict(M0=M0_l, MA=MA_l, DA={L: MA_l[L] - M0_l[L] for L in LAYERS}, Dv1_same_tol=dv, Drem_same_tol=dr,
                        bridge_ok=bridge, M0_le_Drem={L: bool(M0_l[L] <= dr[L] + 1e-9) for L in LAYERS},
                        M_A_strict_inf=bool(lost_at))
    # プロトコル II: 受け手単独定常に送り手の細胞だけを α=1 で加える
    p2 = {}
    for u in [1.0] + adm_steps:
        nA_al = sender_alone_density(sc, u, eps)
        out, fail = sc.run(dict(S=sc.S_star, b=1.0, X=SENDER["Xin"], nA=nA_al, x=sc.x_star), u, eps)
        li = loss_index(sc, out, fail)
        p2[u] = dict(d=by_layer([dev(sc.observables(out), ya, tol_al, li if li is not None else n)]), lost=li is not None, nA_alone=nA_al)
    M0_II = p2[1.0]["d"]
    MA_II = {L: max(p2[u]["d"][L] for u in p2) for L in LAYERS}
    # 閉形式の利得 g（式 8）
    g = None
    if eps > 0:
        nB = base_init["b"] * sc.nB_star
        beta = nB * sc.R_J * sc.J_star / sc.S_star
        peak = (1.0 / (beta * sc.S_star)) * (K_DIL / beta) ** (K_DIL / (beta - K_DIL))
        Ry = sc.R_y
        inside = max(abs(Ry[k]) / (0.5 if k == "individual" else 0.1) for k in Ry if k != "population")
        g = s1["phi"] / leak * max(inside * peak, 1.0 / (0.1 * nB * sc.J_star))
    return dict(receiver=key, leak=eps, baseline_drift=drift, alone_drift=alone_drift,
                density_ratio=base_init["b"], nA_baseline=s1["nA"], X_baseline=s1["X"], qX_baseline=s1["qX"],
                admissible_steps=adm_steps, D_v1=Dv1, D_v1_layer=Dv1_layer, D_v1_step=D_step,
                attained=dict(quantity=att[1], u=att[2]), lost_at=lost_at,
                D_removal=Drem, D_removal_layer=Drem_layer, v2=v2,
                protocolII=dict(M0=M0_II, MA=MA_II, lost={str(u): p2[u]["lost"] for u in p2}),
                g_closed=g, eps_model=eps)


def main():
    t0 = time.time()
    rows = []
    calib = {}
    for key in ["yeast", "ecoli", "lactis", "cell"]:
        sc = Scenario(key)
        # モデル単独の応答係数 R_y（±1%）
        def held(S):
            x, _, _ = sc.internal_ss(S, x0=sc.x_star)
            rr = sc.rr
            res = np.array(rr.simulate(0, 1e-3, 2))
            o = sc.observables({c: res[:, i] for i, c in enumerate(sc.sel)})
            return {k: float(v[-1]) for k, v in o.items()}
        op, om = held(1.01 * sc.S_star), held(0.99 * sc.S_star)
        sc.R_y = {k: (np.log(abs(op[k])) - np.log(abs(om[k]))) / (np.log(1.01) - np.log(0.99)) for k in op}
        x0s = sc.sender_ss(1.0, 0.0)
        calib[key] = dict(S_star=sc.S_star, J_star=sc.J_star, R_J=sc.R_J, Sin=sc.Sin, nB_star=sc.nB_star,
                          R_y={k: float(v) for k, v in sc.R_y.items()},
                          xeno=dict(qX=x0s["qX"], X=x0s["X"], nA=x0s["nA"]))
        for i, leak in enumerate(LEAKS[key]):
            eps = sc.eps_for_share(leak) if (key == "cell" and leak > 0) else leak
            r = run_scenario(sc, eps, leak)
            r["leak"] = leak
            r["v1_published"] = dict(D=V1[key]["D"][i], D_removal=V1[key]["Drem"][i], density_ratio=V1[key]["ratio"][i], lost_at=V1[key]["lost"][i])
            r["rel_err_D"] = (r["D_v1"] / V1[key]["D"][i] - 1) if V1[key]["D"][i] else r["D_v1"]
            r["rel_err_Drem"] = (r["D_removal"] / V1[key]["Drem"][i] - 1) if V1[key]["Drem"][i] else r["D_removal"]
            rows.append(r)
            print(f"{key:7s} leak={leak:<6} D={r['D_v1']:.4g} (v1 {V1[key]['D'][i]}) Drem={r['D_removal']:.4g} (v1 {V1[key]['Drem'][i]}) "
                  f"lost={r['lost_at']} M0pop={r['v2']['alone10']['M0']['population']:.4g} [{time.time()-t0:.0f}s]", flush=True)
    # g: 各受け手の最弱シナリオ
    for key in calib:
        rr = [r for r in rows if r["receiver"] == key and r["leak"] > 0]
        calib[key]["g_closed_weakest"] = rr[0]["g_closed"]
        calib[key]["g_v1"] = V1_G[key]
    # ---- H0 の判定材料 ----
    leaky = [r for r in rows if r["leak"] > 0]
    inner = ["medium", "particle", "molecule_c", "molecule_s", "complex_c", "complex_s", "individual"]
    h0a_max = max(r["v2"]["alone10"]["M0"][L] for r in leaky for L in inner)
    h0b = []
    for r in leaky:
        for L in inner:
            dv, da = r["v2"]["same_tol"]["Dv1_same_tol"][L], r["v2"]["same_tol"]["DA"][L]
            if dv > 0:
                h0b.append(dict(receiver=r["receiver"], leak=r["leak"], layer=L, D_v1=dv, D_A=da, rel=da / dv - 1))
    h0c = {}
    exp = {0.3: [6.9, 4.0, 3.5], 0.1: [1.3, 1.3, 0.35]}
    for e, vals in exp.items():
        for key, pred in zip(["yeast", "ecoli", "lactis"], vals):
            r = next(x for x in rows if x["receiver"] == key and x["leak"] == e)
            m0 = r["v2"]["alone10"]["M0"]["population"]
            h0c[f"{key}_eps{e}"] = dict(pred=pred, M0_pop=m0, formula=(1 - r["density_ratio"]) / 0.1, rel=m0 / pred - 1)
    h0d = []
    for r in rows:
        for name in ("same_tol", "alone10"):
            v = r["v2"][name]
            M0, Dr = max(v["M0"].values()), max(v["Drem_same_tol"].values())
            worst = max(((v["M0"][L] - v["Drem_same_tol"][L]) / max(v["M0"][L], 1e-300), L) for L in LAYERS if v["M0"][L] > 1e-9) if r["leak"] > 0 else (0.0, "-")
            h0d.append(dict(receiver=r["receiver"], leak=r["leak"], tol=name, M0=M0, Drem=Dr, ok=bool(M0 <= Dr * (1 + 1e-9) + 1e-9),
                            rel_gap=(M0 - Dr) / max(Dr, 1e-300) if r["leak"] > 0 else 0.0,
                            per_layer_ok=all(v["M0_le_Drem"].values()), worst_layer=worst[1], worst_layer_rel_shortfall=worst[0]))
    bridge_all = all(all(r["v2"][name]["bridge_ok"].values()) for r in rows for name in ("same_tol", "alone10"))
    H0 = dict(
        H0a=dict(max_M0_inner=h0a_max, passed=bool(h0a_max < 1e-6)),
        H0b=dict(max_abs_rel=max(abs(x["rel"]) for x in h0b), n=len(h0b), passed=bool(max(abs(x["rel"]) for x in h0b) <= 0.01)),
        H0c=dict(items=h0c, passed=bool(all(abs(v["rel"]) <= 0.05 for v in h0c.values()))),
        H0d=dict(passed=bool(all(x["ok"] for x in h0d)), failures=[x for x in h0d if not x["ok"]],
                 n_per_layer_fail=sum(not x["per_layer_ok"] for x in h0d), n=len(h0d),
                 pop_layer_shortfall={f"{x['receiver']}_{x['leak']}": x["worst_layer_rel_shortfall"] for x in h0d if x["tol"] == "alone10" and x["leak"] > 0}),
        bridge_inequality_all=bridge_all,
        xeno_max_dev=max(max(r["D_v1"], r["D_removal"], max(r["v2"]["alone10"]["MA"].values())) for r in rows if r["leak"] == 0),
    )
    repro = dict(max_abs_rel_err_D=max(abs(r["rel_err_D"]) for r in leaky), max_abs_rel_err_Drem=max(abs(r["rel_err_Drem"]) for r in leaky),
                 n_within_1pct_D=sum(abs(r["rel_err_D"]) <= 0.01 for r in leaky), n_within_1pct_Drem=sum(abs(r["rel_err_Drem"]) <= 0.01 for r in leaky),
                 n_leaky=len(leaky), lost_match=all(sorted(r["lost_at"]) == sorted(r["v1_published"]["lost_at"]) for r in rows))
    summary = dict(calibration=calib, scenarios=rows, H0=H0, reproduction=repro, n_runs=sum(8 + 1 + len(r["admissible_steps"]) for r in rows),
                   seconds=time.time() - t0)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    write_table(summary)
    make_figure()
    print(json.dumps(dict(H0={k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a in ("passed", "max_M0_inner", "max_abs_rel")}) for k, v in H0.items()}, repro=repro), indent=1, default=float))


def write_table(s):
    L = ["# E0: v1 の再現と橋渡し\n",
         "D, D_removal は v1 の参照評価（結合ベースライン基準、定常値の 10%、成長率は 50%）。括弧内は v1 表 4 の公表値。",
         "M0, D_A はプロトコル I・単独基準・単独定常値の 10%（全観測量）。pop=集団階層、env=培地、in=細胞内（particle〜individual の最大）。",
         "† は喪失を含む（値は喪失までの読み。定義上の判定値は ∞）。\n",
         "| 受け手 | 漏れ | D (v1) | 誤差 | D_removal (v1) | 誤差 | 喪失 | 密度比 | M0 env | M0 in | M0 pop | D_A env | D_A in | D_A pop | 橋渡し | M0≤D_rem | M0 (II) 最大 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    inner = ["particle", "molecule_c", "molecule_s", "complex_c", "complex_s", "individual"]
    for r in s["scenarios"]:
        v = r["v2"]["alone10"]; p = r["v1_published"]
        dag = "†" if r["lost_at"] else ""
        L.append(f"| {r['receiver']} | {r['leak']} | {r['D_v1']:.3g}{dag} ({p['D']}) | {100*r['rel_err_D']:+.2f}% | {r['D_removal']:.3g} ({p['D_removal']}) | {100*r['rel_err_Drem']:+.2f}% | "
                 f"{','.join('u=%g' % u for u in r['lost_at']) or '–'} | {r['density_ratio']:.3f} | {v['M0']['medium']:.1e} | {max(v['M0'][x] for x in inner):.1e} | {v['M0']['population']:.3g} | "
                 f"{v['DA']['medium']:.3g} | {max(v['DA'][x] for x in inner):.3g} | {v['DA']['population']:.3g} | "
                 f"{'○' if all(v['bridge_ok'].values()) and all(r['v2']['same_tol']['bridge_ok'].values()) else '×'} | {'○' if max(v['M0'].values()) <= max(v['Drem_same_tol'].values())*(1+1e-9)+1e-9 else '×'} | {max(r['protocolII']['M0'].values()):.3g} |")
    L.append("\n（xeno 行の誤差欄は相対誤差ではなく絶対値。）\n\n## 較正と閉形式\n")
    L.append("| 受け手 | S* | J* | R_J | Sin | n_B* | g（式 8、最弱シナリオ） | g (v1) |\n|---|---|---|---|---|---|---|---|")
    for k, c in s["calibration"].items():
        L.append(f"| {k} | {c['S_star']:.4g} | {c['J_star']:.4g} | {c['R_J']:.3g} | {c['Sin']:.4g} | {c['nB_star']:.3g} | {c['g_closed_weakest']:.4g} | {c['g_v1']} |")
    x = s["calibration"]["yeast"]["xeno"]
    L.append(f"\nxeno の定常: q_X = {x['qX']:.3f}, X = {x['X']:.3f}, 密度 = {x['nA']:.3e}（v1: 7.47, 0.60, 4.3e-3）\n")
    H = s["H0"]
    L.append("## H0 の判定\n")
    L.append(f"- H0a（漏れ 15 シナリオの環境・細胞内 M0 < 1e-6）: 最大 {H['H0a']['max_M0_inner']:.2e} → {'成立' if H['H0a']['passed'] else '不成立'}")
    L.append(f"- H0b（環境・細胞内で D_A = D_v1、1% 以内）: 最大相対差 {H['H0b']['max_abs_rel']:.2e}（{H['H0b']['n']} 件）→ {'成立' if H['H0b']['passed'] else '不成立'}")
    L.append("- H0c（集団階層 M0 = (1−密度比)/0.1）: " + "; ".join(f"{k}: {v['M0_pop']:.3g}（予測 {v['pred']}）" for k, v in H["H0c"]["items"].items()) + f" → {'成立' if H['H0c']['passed'] else '不成立'}")
    L.append(f"- H0d（M0 ≤ D_removal、全階層の最大どうし）: {'成立' if H['H0d']['passed'] else '不成立'}。"
             + "破れ: " + ("; ".join(f"{x['receiver']} {x['leak']} [{x['tol']}] M0={x['M0']:.6g} > D_rem={x['Drem']:.6g}（相対 {x['rel_gap']:.1e}）" for x in H['H0d']['failures']) or "なし"))
    L.append(f"  - 階層ごとに見ると {H['H0d']['n_per_layer_fail']}/{H['H0d']['n']} 件で集団階層の M0 が D_removal(集団) を上回る。除去実行が T=6000 分で単独密度に収束しきらないため"
             "（命題 2 の前提「除去実行が単独定常状態に収束するなら」が T 内では満たされない）。集団階層の未達分（(M0−D_rem)/M0、単独 10%）: "
             + ", ".join(f"{k}: {v:.1e}" for k, v in H['H0d']['pop_layer_shortfall'].items()))
    L.append(f"- 橋渡し不等式 D_v1−2M0 ≤ M_A−M0 ≤ D_v1（全階層・全シナリオ・2 種の許容幅）: {'成立' if H['bridge_inequality_all'] else '破れあり'}")
    L.append(f"- xeno（ε=0）の最大偏差: {H['xeno_max_dev']:.2e} 許容幅（単一積分器内の数値誤差。構造的ゼロ）")
    R = s["reproduction"]
    L.append(f"\n## 再現\n\nD: 漏れ {R['n_leaky']} シナリオ中 {R['n_within_1pct_D']} が 1% 以内（最大 {100*R['max_abs_rel_err_D']:.2f}%）。"
             f"D_removal: {R['n_within_1pct_Drem']} が 1% 以内（最大 {100*R['max_abs_rel_err_Drem']:.2f}%）。喪失ステップの一致: {R['lost_match']}。実行数 {s['n_runs']}、{s['seconds']:.0f} 秒。")
    open(os.path.join(OUT, "table.md"), "w").write("\n".join(L) + "\n")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = json.load(open(os.path.join(OUT, "summary.json")))
    rows = [r for r in s["scenarios"] if r["leak"] > 0]
    names = {"yeast": "S. cerevisiae", "ecoli": "E. coli", "lactis": "L. lactis", "cell": "growing cell"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    cols = {"yeast": "#1b6ca8", "ecoli": "#c8553d", "lactis": "#3a7d44", "cell": "#7a5195"}
    ax = axs[0]
    for r in rows:
        ax.loglog(r["v1_published"]["D"], r["D_v1"], "o", color=cols[r["receiver"]], mfc="none" if r["lost_at"] else cols[r["receiver"]])
        ax.loglog(r["v1_published"]["D_removal"], r["D_removal"], "s", color=cols[r["receiver"]], ms=4)
    ax.plot([1e-2, 1e2], [1e-2, 1e2], "k:", lw=0.8)
    ax.set_xlabel("v1 published (Table 4)"); ax.set_ylabel("this code"); ax.set_title("(a) regression: D (o), $D_{removal}$ (s)")
    ax = axs[1]
    x = np.arange(len(rows)); w = 0.2
    lab = [f"{names[r['receiver']][:7]}\n{r['leak']}" for r in rows]
    ax.bar(x - 1.5 * w, [r["D_v1"] for r in rows], w, label="v1: $D$", color="#888888")
    ax.bar(x - 0.5 * w, [r["D_removal"] for r in rows], w, label="v1: $D_{removal}$", color="#cccccc")
    ax.bar(x + 0.5 * w, [max(r["v2"]["alone10"]["M0"].values()) for r in rows], w, label="v2: $M_0$ (alone ref.)", color="#c8553d")
    ax.bar(x + 1.5 * w, [max(r["v2"]["alone10"]["DA"].values()) for r in rows], w, label="v2: $D_A=M_A-M_0$", color="#1b6ca8")
    ax.set_yscale("log"); ax.axhline(1, color="k", ls=":", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6)
    ax.set_ylabel("tolerances"); ax.legend(fontsize=7); ax.set_title("(b) v1 $(D, D_{removal})$ vs v2 $(M_0, D_A)$")
    ax = axs[2]
    for r in rows:
        v = r["v2"]["alone10"]
        ax.loglog((1 - r["density_ratio"]) / 0.1, v["M0"]["population"], "o", color=cols[r["receiver"]], label=names[r["receiver"]])
        ax.loglog(max(r["v2"]["alone10"]["Drem_same_tol"].values()), max(v["M0"].values()), "x", color=cols[r["receiver"]])
    ax.plot([1e-3, 1e2], [1e-3, 1e2], "k:", lw=0.8)
    h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h)); ax.legend(d.values(), d.keys(), fontsize=7)
    ax.set_xlabel("(1 - density ratio)/0.1 (o);  $D_{removal}$, same tol. (x)"); ax.set_ylabel("$M_0$ (population; all levels for x)")
    ax.set_title("(c) presence cost: $M_0$ closed form and $M_0\\leq D_{removal}$")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig2_bridge.png"), dpi=160)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fig":
        make_figure()
    else:
        main()
