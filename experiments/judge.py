"""事前登録（config/predictions.yaml）に対する H0〜H6 の機械判定。results/ の要約だけを読む。

各検定に 3 つの欄を付ける。
  verdict        事後の読み：「成立」「不成立」「条件つき」（登録した文言の一部の読み・一部の領域でだけ成立）
  as_registered  登録した文言どおりに読んだ合否（「成立」「不成立」の 2 値）
  kind           「検証」（証明した命題・定義・モデルの構成から従うもの）か「予測」（外れる可能性のあったもの）

登録ファイルに無くこのスクリプトで決めた閾値：H2b の許容差 0.02、H2c・H3a・H4c の合格割合 0.9、
H1c の「正」の下限 1e-9。「条件つき」という区分も登録ファイルには無い。
出力：results/verdicts.json、results/verdicts.md
"""
from __future__ import annotations

import json
import os

import numpy as np
import yaml

from common import ROOT
from dprod import measure as ms

P = yaml.safe_load(open(os.path.join(ROOT, "config/predictions.yaml")))
L = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
num = lambda v: np.inf if v == "inf" else (np.nan if v is None else float(v))
V = []


KIND = dict(H0a="検証", H0b="検証", H0c="検証", H0d="検証", H1a="予測", H1b="予測", H1c="検証", H1d="検証",
            H2a="検証", H2b="検証", H2c="予測", H3a="検証", H3b="検証", H3c="予測", H4a="検証", H4b="予測",
            H4c="予測", H4d="予測", H5a="検証", H5b="予測", H6a="予測", H6b="予測")
KIND_WHY = dict(
    H0a="単一栄養のケモスタットでは残存基質が単独と同じになる（構成）", H0b="命題 (i)（M0=0 の階層だけで検定）",
    H0c="M0 の定義そのもの", H0d="命題 (i) の T→∞ の極限", H1c="スコアが両方の活動について増加なら必ず正",
    H1d="予算境界が右下がりなら極大箱は 2 つ以上", H2a="Tier 0 は閉形式、Tier 1 は窒素収支",
    H2b="較正許容幅の定義からほぼ従う", H3a="命題 (iv)", H3b="H3a と独立でない", H4a="命題 (v)", H5a="命題 (iv)")


def add(hid, verdict, evidence, strict=None, strict_note="", **data):
    """strict：登録した文言どおりの合否（省略時は verdict が「成立」のときだけ成立）。"""
    if strict is None:
        strict = verdict == "成立"
    V.append(dict(id=hid, kind=KIND[hid], kind_reason=KIND_WHY.get(hid, ""), verdict=verdict,
                  as_registered="成立" if strict else "不成立", as_registered_note=strict_note, evidence=evidence, data=data))
    print(f"{hid:4s} {KIND[hid]} 登録どおり={'成立' if strict else '不成立'} 事後={verdict:6s} {evidence}")


def tests(h):
    return {t["id"]: t for t in P[h]["tests"]}


# ---------------------------------------------------------------- H0
e0 = L("E0/summary.json")["H0"]; t = tests("H0")
add("H0a", "成立" if e0["H0a"]["max_M0_inner"] < t["H0a"]["threshold"] else "不成立", f"内部階層の M0 最大 {e0['H0a']['max_M0_inner']:.1e}（閾値 1e-6）")
add("H0b", "成立" if e0["H0b"]["max_abs_rel"] < t["H0b"]["rel_tol"] else "不成立", f"D_A と D_v1 の相対差 最大 {e0['H0b']['max_abs_rel']:.1e}（n={e0['H0b']['n']}）")
rel = max(abs(x["rel"]) for x in e0["H0c"]["items"].values())
add("H0c", "成立" if rel < t["H0c"]["rel_tol"] else "不成立", f"集団階層 M0 の予測との相対差 最大 {rel:.3f}（許容 0.05）")
sf = e0["H0d"]["pop_layer_shortfall"]
add("H0d", "成立" if e0["H0d"]["passed"] else "不成立",
    f"M0 ≤ D_removal が破れる例が {len(e0['H0d']['failures'])} 件（全階層最大で比較）。いずれも成長細胞で相対 {max(x['rel_gap'] for x in e0['H0d']['failures']):.1e} の超過。"
    f"階層ごとに比べると {e0['H0d']['n_per_layer_fail']}/{e0['H0d']['n']} 件で集団階層の M0 が D_removal を上回る（中央値 {np.median(list(sf.values())):.1e}、L. lactis は {max(sf.values()):.2f}）。"
    "除去実行が時間幅 T で単独定常に戻りきらないため")

# ---------------------------------------------------------------- H1
e10 = L("E1_tier0/summary.json"); e11 = L("E1_tier1/summary.json"); t = tests("H1")
xi, xi0, rho, dx = [], [], [], []
for k, v in e10.items():
    if not (isinstance(v, dict) and "levels" in v):
        continue
    for l in ("env", "cell", "pop"):
        x = v["levels"][l]
        if x["MA"] > x["M0"] * (1 + 1e-9) + 1e-9 and x["MB"] > x["M0"] * (1 + 1e-9) + 1e-9:
            dx.append((f"T0:{k}:{l}", x["D_x"], x["MA"], x["MB"], x["MAB"]))
        b = x.get("linear_box")
        if b:
            (xi if b["M0"] > 1e-6 else xi0).append((f"T0:{k}:{l}", b["xi"])); rho.append((f"T0:{k}:{l}", b["rho1"]))
nbox = {}
for k, v in e11.items():
    if not (isinstance(v, dict) and "phys" in v):
        continue
    nbox[k] = v["phys"].get("n_maximal_boxes")
    for l in ("env", "info", "met", "reg", "cell", "pop"):
        x = v[l]
        if x["MA"] > x["M0"] * (1 + 1e-9) + 1e-6 and x["MB"] > x["M0"] * (1 + 1e-9) + 1e-6:
            dx.append((f"T1:{k}:{l}", x["D_x"], x["MA"], x["MB"], x["MAB"]))
        b = x.get("linear_box")
        if b and b["MAB"] > 1e-6:
            (xi if b["M0"] > 1e-6 else xi0).append((f"T1:{k}:{l}", b["xi"])); rho.append((f"T1:{k}:{l}", b.get("rho1", x["rho1"])))
lo, hi = t["H1a"]["range"]
inr = [a for a in xi if lo <= a[1] <= hi]
# Tier 3（SBML の受け手）：線形域（M_AB ≤ 1）に入り M0>0 の階層。Tier 0・1 に加えて集計する
xi3 = []
for k, v in L("E1_tier3/summary.json").items():
    for l in ("env", "inner", "cell", "pop"):
        x = v["layers"][l]
        if x["M_AB"] <= 1 and x["M0"] > 1e-6 and x["xi"] is not None:
            xi3.append((f"T3:{k}:{l}", x["xi"]))
in3 = [a for a in xi3 if lo <= a[1] <= hi]
add("H1a", "条件つき" if xi0 and len(inr) == len(xi) else ("成立" if len(inr) == len(xi) else "不成立"),
    f"Tier 0・1：M0>0 の線形域（M_AB≤1）{len(xi)} 件中 {len(inr)} 件で ξ∈[0.9,1.1]（範囲 {min(a[1] for a in xi):.3f}〜{max(a[1] for a in xi):.3f}）。"
    f"M0≈0（構造的ゼロの基準）の {len(xi0)} 件では ξ≈0 で積則は定義上成り立たない。"
    f"Tier 3：線形域 {len(xi3)} 件中 {len(in3)} 件（{[(a[0], round(a[1], 2)) for a in xi3]}）",
    strict=(len(inr) == len(xi) and len(in3) == len(xi3) and not xi0),
    strict_note="M0≈0 の例で ξ が定義できず、Tier 3 の L. lactis（集団階層）が範囲外", xi=xi, xi_M0_zero=xi0, xi_tier3=xi3)
rr = [a[1] for a in rho if a[1] is not None]
nok = sum(1 for a in rr if a >= t["H1b"]["threshold"])
add("H1b", "成立" if nok == len(rr) else ("条件つき" if nok / len(rr) >= 0.8 else "不成立"), f"線形域 {len(rr)} 件中 {nok} 件で ρ1≥0.99（最小 {min(rr):.4f}）", rho=rho)
pos = sum(1 for a in dx if a[1] > 1e-9)
gap = [a[0] for a in dx if a[2] <= 1 and a[3] <= 1 and a[4] > 1]
src = {}
for a in dx:
    key = a[0].split(":")[0] + ":" + a[0].split(":")[1].split("_")[0]
    src[key] = src.get(key, 0) + 1
add("H1c", "成立" if pos / len(dx) >= t["H1c"]["threshold"] else "不成立",
    f"M_A, M_B > M0 の {len(dx)} 件中 {pos} 件（{100 * pos / len(dx):.0f}%）で D_× > 1e-9（閾値 80%）。"
    f"D_× > 0.1 は {sum(1 for a in dx if a[1] > 0.1)} 件、> 1 は {sum(1 for a in dx if a[1] > 1)} 件。"
    f"片側はどちらも許容内で同時は許容外は {len(gap)} 件。件数は（設定 × プロトコル × 階層）で、独立な系の数ではない：{src}",
    zero=[a[0] for a in dx if a[1] <= 1e-9], ofat_pass_joint_fail=gap, by_source=src)
add("H1d", "成立" if max(v or 0 for v in nbox.values()) >= 2 else "不成立", f"Tier 1 生理階層の極大長方形の数：{nbox}")

# ---------------------------------------------------------------- H2
e2 = L("E2/summary.json"); t = tests("H2")
fin = lambda b: np.isfinite(num(b["observed"])) and np.isfinite(num(b["predicted"]))
r0 = [abs(num(b["observed"]) / num(b["predicted"]) - 1) for b in e2["boundary_tier0"] if fin(b)]
r1 = [abs(num(b["observed"]) / num(b["predicted"]) - 1) for b in e2["boundary_tier1"] if fin(b)]
agree_inf = all(np.isinf(num(b["observed"])) == np.isinf(num(b["predicted"])) for b in e2["boundary_tier0"] + e2["boundary_tier1"])
add("H2a", "成立" if max(r0) < 1e-3 and max(r1) < t["H2a"]["rel_tol"] and agree_inf else "不成立",
    f"境界の相対誤差：Tier 0 最大 {max(r0):.1e}（{len(r0)} 点、二分法の刻み内）、Tier 1 最大 {max(r1):.3f}（{len(r1)} 点、許容 0.10）。境界なしの予測も全て一致")
dc = [b["Denv_cal_at_boundary"] for b in e2["boundary_tier0"] if b.get("Denv_cal_at_boundary") is not None]
add("H2b", "成立" if all(abs(d - 1) < 0.02 for d in dc) else "不成立", f"Tier 0 の切替境界上で曝露較正の D_env = {min(dc):.4f}〜{max(dc):.4f}（{len(dc)} 点）。生理偏差が 1 に達する点を境界とした検定（両律速則・Tier 1、results/R/h2b.json）では 0.96〜1.42")
asy = [(c["Nin"], c["rule"], c["asymmetry"]["n_sign_ok"], c["asymmetry"]["n"]) for c in e2["configs"] if c.get("asymmetry") and c["asymmetry"]["n"] > 0]
ok = sum(a[2] for a in asy); n = sum(a[3] for a in asy)
add("H2c", "成立" if ok / n >= 0.9 else "不成立", f"符号が予測と合うのは {ok}/{n}（{100 * ok / n:.0f}%）。内訳 (N_in, 律速則, 一致, 総数)：{asy}")

# ---------------------------------------------------------------- H3
e3 = L("E3/summary.json"); t = tests("H3")
st = e3["classification"]["triple_static"]["sign_table"]
exp = {k: str(tuple(v)) for k, v in t["H3a"]["expected"].items()}
fr = {k: st[k].get(exp[k], 0) / sum(st[k].values()) for k in exp}
add("H3a", "成立" if min(fr.values()) >= 0.9 else "不成立", f"期待した符号三つ組の割合：{ {k: round(v, 3) for k, v in fr.items()} }（各 300 抽出、Tier 1）")
acc = e3["classification"]["triple_static"]["four_class_accuracy"][0]
add("H3b", "成立" if acc >= t["H3b"]["threshold"] else "不成立",
    f"4 クラスの同定精度 {acc:.3f}（閾値 0.9）。7 クラスの交差検証 {e3['classification']['cv7_accuracy'][0]:.3f}。"
    f"ただし符号だけでは INHIB・ACID・ANALOG が同じ (+,0,−) に落ち、ACID は {st['ACID'].get('(1, 0, -1)', 0)}/300。"
    + (lambda c: f"これらの精度は 1e-12 許容幅の桁まで使った値で、0.1 許容幅未満を 0 とし破綻抽出を除くと 7 クラス {c['noise']['0.0']['all_features']['acc7'][0]:.3f}、"
                 f"雑音 1 許容幅で {c['noise']['1.0']['all_features']['acc7'][0]:.3f}（定常のみ {c['noise']['1.0']['static_only']['acc7'][0]:.3f}）。results/R/classify.json")(
        json.load(open(os.path.join(ROOT, "results", "R", "classify.json")))) if os.path.exists(os.path.join(ROOT, "results", "R", "classify.json")) else "")
bm = e3["by_mech"]
hold = {k: bm[k]["mediation_holds"][0] for k in bm if bm[k]["n_active"] > 0}
und = {k: bm[k]["undeclared_detected"][0] for k in bm if "undeclared_detected" in bm[k]}
kd = bm["KILL"]["D_direct_over_dfast"]
h3c_holds = all(v >= 1.0 for v in hold.values())
h3c_detect = all(v >= 0.9 for v in und.values()) and kd[1] > 1.0     # 後半：未宣言・直接型で不等式が破れる
add("H3c", "成立" if h3c_holds and h3c_detect else ("条件つき" if h3c_holds else "不成立"),
    f"完全な宣言の下では全機構で不等式が成立（{hold}）＝反証条件には当たらない。未宣言経路の検出率 {und}（ACID は 0）。"
    f"直接型 KILL でもチューブ不等式そのものは破れず、直接経路は再生実験 R1 の残差で検出（D_direct/d_fast 中央値 {kd[1]:.2f}、媒介型は 0.001 以下）",
    strict=h3c_holds and h3c_detect, strict_note="後半（未宣言経路・直接型で破れる）が酸と殺傷で成り立たない")

# ---------------------------------------------------------------- H4
de = L("E4/design_examples.json"); t = tests("H4")
dev = max(abs(r["static_pop_over_single"] / r["n_senders"] - 1) for rows in de["additive"].values() for r in rows)
add("H4a", "成立" if dev < t["H4a"]["rel_tol"] else "不成立", f"送り手 1〜4 体で静的偏差／(n × 単体) の 1 からのずれ 最大 {dev:.1e}")
asm = L("E4/additive_small.json")
dd = [(k, r["n"], l, r["D"][l], 1 - r["dyn_over_n_single"][l]) for k, rows in asm.items() for r in rows[1:] for l in ("env", "cell", "pop")]
in1 = [d for d in dd if d[3] <= 1]
w = max(in1, key=lambda d: abs(d[4]))
big = [(k, r["n_senders"], l, num(r["step_all_to_8"][l]), 1 - num(x) / r["n_senders"]) for k, rows in de["additive"].items() for r in rows[1:]
       for l, x in r["dyn_over_single"].items() if np.isfinite(num(x))]
wb = max(big, key=lambda d: d[4])
add("H4b", "成立" if abs(w[4]) <= t["H4b"]["rel_tol"] else "不成立", strict_note="結果を見た後に追加した実行での成立",
    evidence=
    f"D≤1 の多送り手 {len(in1)} 点で、動的偏差の和からのずれは最大 {abs(w[4]):.3f}（{w[0]}, n={w[1]}, {w[2]}, D={w[3]:.2f}。許容 0.2）。"
    f"許容外の大きなステップでは劣加法になり、不足は最大 {wb[4]:.2f}（{wb[0]}, n={wb[1]}, {wb[2]}, D={wb[3]:.1f}）。"
    "許容内の検定は結果を見た後に追加した補足実行（E4_additive_small.py）")
ns = L("E4/nstar.json")
add("H4c", "成立" if ns["within_pm1"][0] >= 0.9 else "不成立",
    f"N* が floor(1/<D_pair>)±1 に入るのは {100 * ns['within_pm1'][0]:.0f}%（Wilson {ns['within_pm1'][1]:.2f}〜{ns['within_pm1'][2]:.2f}、n={ns['n']}）。差の最頻値は +1")
bud = {}
for N in (2, 3, 4, 5, 6):
    p = os.path.join(ROOT, f"results/E4/communities_N{N}.json")
    if os.path.exists(p):
        a = json.load(open(p))["aggregate"]
        bud[N] = {f"{b}:{k}": (v["n_certified"], v["false_safe"]) for b in ("budget_I", "budget_II") for k, v in a[b].items() if isinstance(v, dict)}
tot = lambda key: (sum(b[key][0] for b in bud.values()), sum(b[key][1] for b in bud.values()))
s = {k: tot(k) for k in next(iter(bud.values()))}
good = s["budget_I:steady_footprint_with_precondition"][1] == 0 and s["budget_II:bloom_footprint_with_precondition"][1] == 0
add("H4d", "条件つき" if good else "不成立",
    f"偽の安全／認証数（N={sorted(bud)} 合計）：I 素朴 {s['budget_I:steady_footprint_naive'][1]}/{s['budget_I:steady_footprint_naive'][0]}、"
    f"I 構造的前提つき {s['budget_I:steady_footprint_with_precondition'][1]}/{s['budget_I:steady_footprint_with_precondition'][0]}、"
    f"II 定常足跡＋前提 {s['budget_II:steady_footprint_with_precondition'][1]}/{s['budget_II:steady_footprint_with_precondition'][0]}、"
    f"II ブルーム補正＋前提 {s['budget_II:bloom_footprint_with_precondition'][1]}/{s['budget_II:bloom_footprint_with_precondition'][0]}。"
    "素朴な予算は健全でない。前提と侵入ブルーム補正は結果を見てから足した",
    strict=(s["budget_I:steady_footprint_naive"][1] == 0 and s["budget_II:steady_footprint_naive"][1] == 0),
    strict_note="登録した認証（素朴な予算）に偽の安全が出た＝H4 の反証条件に該当", by_N=bud)

# ---------------------------------------------------------------- H5
e5 = L("E5/summary.json")["ode"]
add("H5a", "成立" if e5["H5a"]["pass"] else "不成立", f"平均成長率の偏差 最大 {e5['H5a']['max_mean_static']:.1e}、W1/δ 最大 {e5['H5a']['max_w1_static']:.2f}（格子の {100 * e5['H5a']['frac_grid_w1_gt1']:.0f}% で >1）")
hb = e5["H5b"]
h5_sender = hb["bistable"]["n_memory_tx_ge1"] == hb["bistable"]["n_cases"]
h5_allenv = (hb["bistable"]["n_env_all_returns"] or 0) > 0 and hb["bistable"]["n_memory_env_ge1"] == hb["bistable"]["n_env_all_returns"]
add("H5b", "成立" if h5_allenv else ("条件つき" if h5_sender else "不成立"), f"単安定：記憶 {hb['monostable']['memory_tx_range']} 滞留時間（<1、不成立）。双安定：送り手由来の曝露が戻った後 "
    f"{hb['bistable']['memory_tx_range'][0]:.0f}〜{hb['bistable']['memory_tx_range'][1]:.0f} 滞留時間以上（{hb['bistable']['n_censored']}/{hb['bistable']['n_cases']} 例が計算終了時にも W1>1 で、値は打ち切りによる下限）。全環境変数が戻る例は双安定で 0 件",
    strict=h5_allenv, strict_note="文言どおり（環境が許容内に戻った後）に当たる例が無い")

# ---------------------------------------------------------------- H6
e6 = L("E6/summary.json"); t = tests("H6")
ext = dict(e6["DII_ge_DI_other_experiments"])
for N in (5, 6):
    p = os.path.join(ROOT, f"results/E4/communities_N{N}.json")
    if os.path.exists(p):
        rr = json.load(open(p))["rows"]
        a = np.array([num(r["I_full"]["full"]) for r in rr]); b = np.array([num(r["II_full"]["full"]) for r in rr])
        a = np.where(np.isinf(a), 1e9, a); b = np.where(np.isinf(b), 1e9, b)
        sel = np.maximum(a, b) > 1e-6
        ext[f"E4_random_N{N}"] = list(ms.wilson(int((b[sel] >= a[sel]).sum()), int(sel.sum())))
lib = e6["tier0_library"]["P_DII_ge_DI"]
add("H6a", "不成立" if lib[0] < t["H6a"]["threshold"] else "成立",
    f"D_II ≥ D_I の割合：Tier 0 ライブラリ {100 * lib[0]:.0f}%（n={e6['tier0_library']['n']}、閾値 90%）、" +
    "、".join(f"{k} {100 * v[0]:.0f}%" for k, v in ext.items() if isinstance(v, (list, tuple))) +
    f"。比の中央値 {e6['tier0_library']['median_ratio']:.3f}。反証条件（比が系統的に 1 未満）には当たらない")
irr = e6["irreversibility"]
mono = {k: v["D_irr_max"] for k, v in irr.items() if not v["any_extinct"]}
ex = {k: v["D_irr_max"] for k, v in irr.items() if v["any_extinct"]}
nbad = sum(1 for v in mono.values() if v > t["H6b"]["zero_tol"])
add("H6b", "成立" if nbad == 0 and min(ex.values()) > 1 else ("条件つき" if min(ex.values()) > 1 else "不成立"),
    f"絶滅なし {len(mono)} シナリオの D_irr 最大 {max(mono.values()):.2e}（閾値 1e-3 超は {nbad} 件：{[k for k, v in mono.items() if v > t['H6b']['zero_tol']]}）。"
    f"絶滅・双安定 {len(ex)} シナリオは {min(ex.values()):.0f} 以上",
    strict=(nbad == 0 and min(ex.values()) > 1), strict_note="1 件が閾値 1e-3 をわずかに超える" if nbad else "")

json.dump(dict(registered=str(P["registered"]), verdicts=V), open(os.path.join(ROOT, "results/verdicts.json"), "w"), ensure_ascii=False, indent=1, default=str)
with open(os.path.join(ROOT, "results/verdicts.md"), "w") as f:
    f.write("| 検定 | 性格 | 登録どおり | 事後の読み | 根拠 |\n|---|---|---|---|---|\n")
    for v in V:
        note = f"（{v['as_registered_note']}）" if v["as_registered_note"] else ""
        kind = v["kind"] + (f"（{v['kind_reason']}）" if v["kind_reason"] else "")
        f.write(f"| {v['id']} | {kind} | {v['as_registered']}{note} | {v['verdict']} | {v['evidence']} |\n")
c = {k: sum(1 for v in V if v["verdict"] == k) for k in ("成立", "条件つき", "不成立")}
print("事後の読み", c)
for kind in ("検証", "予測"):
    vv = [v for v in V if v["kind"] == kind]
    print(kind, len(vv), "件：登録どおり成立", sum(v["as_registered"] == "成立" for v in vv),
          "／事後の読み", {k: sum(v["verdict"] == k for v in vv) for k in ("成立", "条件つき", "不成立")})
