"""機構プロファイルの分類を、測定できる大きさの特徴量だけで評価し直す。

入力：results/E3/profiles.json（E3_profiles.py が出力）、results/E3/summary.json、results/R/t0mech.json
出力：results/R/classify.json

元の評価（E3_profiles.classify）は 1e-12 許容幅を下限とする符号つき対数を特徴量にしており、
効果が事実上ゼロの抽出まで「同定」していた。ここでは
  (1) 受け手が破綻した抽出（定義上 D=∞）を別に数えて除く
  (2) 0.1 許容幅未満の偏差を 0 とみなす（符号表も、分類の特徴量も）
  (3) どの特徴量も 0.1 許容幅に届かない抽出は「検出できない」として正解に数えない
  (4) 測定雑音（許容幅単位の正規雑音）を訓練・評価の両方に加える
  (5) Tier 1 で訓練し、別のモデル（Tier 0 の機構ライブラリ）で評価する
"""
from __future__ import annotations

import json
import os

import numpy as np

from common import ROOT, save
from dprod import measure as ms

FLOOR = 0.1          # 許容幅の 0.1 倍未満は測定できないとみなす
MECHS = ("XENO", "COMP", "INHIB", "ACID", "ANALOG", "KILL", "FEED")
CLASS4 = {"XENO": "none", "COMP": "(0,0,-)", "INHIB": "(+,0,-)", "ACID": "(+,0,-)", "ANALOG": "(+,0,-)", "KILL": "(+,+,-)", "FEED": "(0,0,+)"}
L = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
num = lambda v: np.inf if v == "inf" else (-np.inf if v == "-inf" else (np.nan if v is None else float(v)))


def feat(Z):
    """|z| < FLOOR は 0。それ以上は符号つきの log10(|z|/FLOOR)（上限 3 桁）。"""
    a = np.abs(Z)
    return np.where(a >= FLOOR, np.sign(Z) * (np.minimum(np.log10(np.maximum(a, FLOOR) / FLOOR), 3.0) + 0.5), 0.0)


def sign3(z):
    return tuple(int(np.sign(x)) if abs(x) >= FLOOR else 0 for x in z)


def cv_acc(Z, y, sigma, seed=0, nrep=3):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    hit = tot = 0
    conf = None
    for rep in range(nrep if sigma > 0 else 1):
        rng = np.random.default_rng(seed + rep)
        X = feat(Z + sigma * rng.standard_normal(Z.shape))
        clf = RandomForestClassifier(n_estimators=300, random_state=rep)
        pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=rep))
        hit += int((pred == y).sum()); tot += len(y)
        from sklearn.metrics import confusion_matrix
        c = confusion_matrix(y, pred, labels=sorted(set(y)))
        conf = c if conf is None else conf + c
    return ms.wilson(hit, tot), conf


def main():
    prof = L("E3/profiles.json")
    keys = sorted(k for k in prof[0]["profile"] if (":zT" in k or ":zext" in k) and ":chem:" not in k and ":env:Nsh" not in k)
    Zall = np.array([[num(r["profile"].get(k, 0.0)) for k in keys] for r in prof])
    Zall = np.nan_to_num(Zall, nan=0.0, posinf=1e3, neginf=-1e3)
    mech = np.array([r["mech"] for r in prof])
    broke = np.array([any(np.isfinite(num(r["profile"].get(f"{nm}:tau", "inf"))) for nm in ("static", "step", "inv")) for r in prof])
    out = dict(floor=FLOOR, n_features=len(keys), n_draws=len(prof))
    out["breakdown_by_mech"] = {m: int(broke[mech == m].sum()) for m in MECHS}

    # ---- 符号表（破綻を除き、絶対閾値 0.1 許容幅）
    tri = ["static:env:C0:zT", "static:cell:lam:zT", "static:pop:n:zT"]
    ti = [keys.index(k) for k in tri]
    table = {}
    for m in MECHS:
        sel = (mech == m) & ~broke
        t = {}
        for z in Zall[sel][:, ti]:
            t[str(sign3(z))] = t.get(str(sign3(z)), 0) + 1
        table[m] = dict(n=int(sel.sum()), signs=t)
    out["sign_table_floor0.1_no_breakdown"] = table

    # ---- 検出できる抽出（定常・過渡のどれかの特徴量が 0.1 許容幅以上）
    Z = Zall[~broke]; y = mech[~broke]
    detectable = (np.abs(Z) >= FLOOR).any(axis=1)
    out["undetectable_by_mech"] = {m: [int((~detectable[y == m]).sum()), int((y == m).sum())] for m in MECHS}
    stat = [i for i, k in enumerate(keys) if k.startswith("static") and ":zT" in k]
    det_static = (np.abs(Z[:, stat]) >= FLOOR).any(axis=1)
    out["undetectable_static_by_mech"] = {m: [int((~det_static[y == m]).sum()), int((y == m).sum())] for m in MECHS}

    # ---- 雑音つきの交差検証（7 機構と、符号で決まる 5 クラス）
    y4 = np.array([CLASS4[m] for m in y])
    out["noise"] = {}
    for sigma in (0.0, 0.1, 0.3, 1.0):
        d = {}
        for name, cols in (("all_features", list(range(len(keys)))), ("static_only", stat)):
            a7, c7 = cv_acc(Z[:, cols], y, sigma)
            a5, c5 = cv_acc(Z[:, cols], y4, sigma)
            d[name] = dict(acc7=a7, acc5=a5, confusion7=c7.tolist(), labels7=sorted(set(y)), confusion5=c5.tolist(), labels5=sorted(set(y4)))
        out["noise"][str(sigma)] = d
        print("sigma", sigma, {k: (round(v["acc7"][0], 3), round(v["acc5"][0], 3)) for k, v in d.items()}, flush=True)

    # ---- 別モデル（Tier 0）での評価：共通の 18 特徴量（残存基質・成長率・密度 × 3 実行 × zT, zext）
    t0 = L("R/t0mech.json")
    ck = sorted(k for k in t0[0]["profile"] if ":zT" in k or ":zext" in k)
    ck = [k for k in ck if k in keys]
    ci = [keys.index(k) for k in ck]
    Z0 = np.nan_to_num(np.array([[num(r["profile"][k]) for k in ck] for r in t0]), nan=0.0, posinf=1e3, neginf=-1e3)
    m0 = np.array([r["mech"] for r in t0])
    b0 = np.array([any(np.isfinite(num(r["profile"][f"{nm}:tau"])) for nm in ("static", "step", "inv")) for r in t0])
    from sklearn.ensemble import RandomForestClassifier
    cross = {}
    for sigma in (0.0, 0.3):
        rng = np.random.default_rng(1)
        clf = RandomForestClassifier(n_estimators=300, random_state=0).fit(feat(Z[:, ci] + sigma * rng.standard_normal(Z[:, ci].shape)), y4)
        Xt = feat(Z0[~b0] + sigma * rng.standard_normal(Z0[~b0].shape))
        pred = clf.predict(Xt)
        true = np.array([CLASS4[m] for m in m0[~b0]])
        by = {m: [int((pred[m0[~b0] == m] == true[m0[~b0] == m]).sum()), int((m0[~b0] == m).sum())] for m in sorted(set(m0))}
        cross[str(sigma)] = dict(acc5=ms.wilson(int((pred == true).sum()), len(true)), by_mech=by,
                                 predicted={m: {c: int((pred[m0[~b0] == m] == c).sum()) for c in sorted(set(pred))} for m in sorted(set(m0))})
        print("cross-model sigma", sigma, cross[str(sigma)]["acc5"], by, flush=True)
    out["cross_model_tier0"] = dict(n=int((~b0).sum()), n_breakdown=int(b0.sum()), features=ck, results=cross,
                                    sign_table={m: {str(sign3(z)): int(c) for z, c in zip(*np.unique(np.array([sign3(z) for z in Z0[(m0 == m) & ~b0][:, [ck.index(k) for k in tri]]]), axis=0, return_counts=True))} for m in sorted(set(m0))})

    # ---- 媒介：再生実験の残差による未宣言経路の検出（E3 の再実行で追加した R2_resid_only）
    rows = L("E3/summary.json")["rows"]
    med = {}
    for m in MECHS:
        rr = [r for r in rows if r["mech"] == m and r["d_fast"] > FLOOR]
        d = dict(n_active_above_floor=len(rr))
        if rr:
            full = np.array([r["D_direct"] for r in rr]); df = np.array([r["d_fast"] for r in rr])
            d["full_declaration_residual_over_d"] = np.quantile(full / df, [0.05, 0.5, 0.95])
            d["full_declaration_flagged"] = ms.wilson(int((full > np.maximum(FLOOR, 0.1 * df)).sum()), len(rr))
            only = [r["R2_resid_only"]["C0"] for r in rr if "R2_resid_only" in r]
            if only:
                only = np.array(only); df2 = np.array([r["d_fast"] for r in rr if "R2_resid_only" in r])
                d["substrate_only_residual_over_d"] = np.quantile(only / df2, [0.05, 0.5, 0.95])
                d["substrate_only_flagged"] = ms.wilson(int((only > np.maximum(FLOOR, 0.1 * df2)).sum()), len(only))
        med[m] = d
        print("replay", m, {k: (np.round(v, 3).tolist() if isinstance(v, (np.ndarray, tuple, list)) else v) for k, v in d.items()}, flush=True)
    out["replay_residual"] = med
    save("classify", out, sub="R")


if __name__ == "__main__":
    main()
