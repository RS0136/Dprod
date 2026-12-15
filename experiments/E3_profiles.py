"""E3：符号プロファイルと階層間の伝達。機構 7 種 × パラメータ 300 抽出（Tier 1、鏡像ツイン、窒素は非共有）。

(a) 同定、(b) 媒介（再生 R1〜R3、チューブ試験、未宣言経路）、(c) 命題 5 の恒等式。"""
from __future__ import annotations

import itertools

import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.protocols import Runner

MECHS = ("XENO", "COMP", "INHIB", "ACID", "ANALOG", "KILL", "FEED")
NDRAW = 300
U0 = np.array([0.2, 0.2])
UHI = np.array([0.2, 0.6])
RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)
FAST = ("info", "met", "reg", "cell")
N_R3 = 40


def build(mech, seed):
    rng = np.random.default_rng(1000 * MECHS.index(mech) + seed)
    f = lambda: float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))
    s, sens, wp = f(), f(), float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    kw = {}
    if mech == "INHIB":
        kw = dict(KI=20.0 * sens)
    elif mech == "ACID":
        kw = dict(Kh=20.0 * sens, beta=float(rng.uniform(0.0, 15.0)))
    elif mech == "ANALOG":
        kw = dict(kapx=5e-4 / sens)
    m = ha.twin(Nin=1e9, mech={"COMP": "LEAK"}.get(mech, mech), strength=s, wpmax=100.0 * wp, **kw)
    return m, dict(strength=s, sens=sens, wp=wp)


def fast_dev(R, tr1, u1, m1, tr2, u2, m2, ub, levels=FAST):
    """2 つの軌道の間の、受け手の速い生理階層の偏差（許容幅単位、sup）。階層別 dict も返す。"""
    o1 = R.m.observe(tr1, u1, m1, 0); o2 = R.m.observe(tr2, u2, m2, 0)
    tols, _ = R.tol(0, ub)
    out = {}
    for l in levels:
        out[l] = float(np.max(np.abs(o1[l][1] - o2[l][1]) / tols[l]))
    return max(out.values()), out


def job(mech, seed):
    m, par = build(mech, seed)
    R = Runner(m, **RK)
    t = R.t
    rec = dict(mech=mech, seed=seed, par=par)
    # ---- (a) 符号プロファイル
    r0 = R.run_I((0, 1), U0, U0, receivers=(0,))[0]
    r1 = R.run_I((0, 1), np.array([0.2, 0.6]), U0, receivers=(0,))[0]
    r2 = R.run_II(0, (1,), UHI, keep=True)
    prof = {}
    for nm, r in (("static", r0), ("step", r1), ("inv", r2)):
        for l, v in r["levels"].items():
            for k, name in enumerate(v["names"]):
                prof[f"{nm}:{l}:{name}:zT"] = float(v["zT"][k])
                prof[f"{nm}:{l}:{name}:zext"] = float(v["zext"][k])
            prof[f"{nm}:{l}:fp0.5"] = v["fp"][0.5]
        prof[f"{nm}:tau"] = r["tau"]
    rec["profile"] = prof
    rec["triple_static"] = [prof["static:env:C0:zT"], prof["static:cell:lam:zT"], prof["static:pop:n:zT"]]
    rec["triple_inv"] = [prof["inv:env:C0:zT"], prof["inv:cell:lam:zT"], prof["inv:pop:n:zT"]]
    rec["D_static"] = r0["D"]; rec["D_inv"] = r2["D"]
    # ---- (c) 命題 5 の恒等式（侵入実行）
    traj = r2["traj"]; U = r2["U"]; MASK = r2["MASK"]
    oc = ha.observe_traj(np.ascontiguousarray(traj[:, 0]), U[0], 0, m.par)
    oa = ha.observe_traj(np.ascontiguousarray(traj[:, 1]), U[1], 0, m.par)
    nb, na_ = m._b(0), m._b(1)
    death = m.par.kappa[0, 1] * traj[:, 0, na_] * traj[:, 0, na_ + 2 + 6]
    integrand = (oc[:, 0] - oa[:, 0]) - death
    rhs = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(t))])
    lhs = np.log(traj[:, 0, nb] / traj[:, 1, nb])
    rec["prop5_err"] = float(np.max(np.abs(lhs - (lhs[0] + rhs))))
    rec["prop5_scale"] = float(np.max(np.abs(lhs)))
    # ---- (b) 媒介：再生とチューブ（侵入実行、送り手は高活動）
    ub = 0.2
    env = m.env_index(0)
    names = list(env.keys()); cidx = [env[nm] for nm in names]
    Ec = traj[:, 0, cidx]; Ea = traj[:, 1, cidx]
    ua1 = U[1]; ma1 = MASK[1]
    d_coupled, d_lev = fast_dev(R, traj[:, 0], U[0], MASK[0], traj[:, 1], ua1, ma1, ub)
    rec["d_fast"] = d_coupled; rec["d_fast_levels"] = d_lev
    rec["d_env"] = r2["D_env"]
    # R1 完全再生
    rp = R.run_clamped(0, ub, cidx, t, Ec, keep=True)["traj"]
    rec["D_direct"] = fast_dev(R, rp, ua1, ma1, traj[:, 0], U[0], MASK[0], ub)[0]
    rec["D_mediated"] = fast_dev(R, rp, ua1, ma1, traj[:, 1], ua1, ma1, ub)[0]

    def tube(sel):
        """宣言した環境変数 sel の曝露チューブ [e^a + min Δe, e^a + max Δe] の両端（2^m 本）での速い階層の最大偏差。"""
        dE = Ec[:, sel] - Ea[:, sel]
        lo = np.maximum(Ea[0, sel] + np.minimum(dE.min(axis=0), 0.0), 0.0)
        hi = Ea[0, sel] + np.maximum(dE.max(axis=0), 0.0)
        best = 0.0
        if np.abs(dE).max() == 0.0:
            return 0.0
        seen = set()
        for sg in itertools.product((0, 1), repeat=len(sel)):
            val = np.where(np.array(sg) == 0, lo, hi)
            key = tuple(val)
            if key in seen or np.array_equal(val, Ea[0, sel]):
                continue
            seen.add(key)
            tr = R.run_clamped(0, ub, [cidx[j] for j in sel], np.array([0.0, R.T]), np.stack([val, val]), keep=True)["traj"]
            best = max(best, fast_dev(R, tr, ua1, ma1, traj[:, 1], ua1, ma1, ub)[0])
        return best
    B = tube(list(range(len(names))))
    rec["tube_bound"] = B
    rec["kappa_tight"] = d_coupled / B if B > 0 else (0.0 if d_coupled < 1e-9 else np.inf)
    rec["mediation_holds"] = bool(d_coupled <= B * (1 + 1e-4) + 1e-7)
    rec["Gamma"] = B / rec["d_env"] if rec["d_env"] > 0 else None
    if len(names) > 1:
        # 未宣言経路：化学種を宣言から外す（C0 だけ）
        B1 = tube([0])
        rec["undeclared_bound"] = B1
        rec["undeclared_detected"] = bool(d_coupled > B1 * (1 + 1e-4) + 1e-7)
        # R2 単一経路の再生（他の変数は単独軌道）
        single, resid = [], []
        for j in range(len(names)):
            E = Ea.copy(); E[:, j] = Ec[:, j]
            tr = R.run_clamped(0, ub, cidx, t, E, keep=True)["traj"]
            single.append(fast_dev(R, tr, ua1, ma1, traj[:, 1], ua1, ma1, ub)[0])
            # 変数 j だけを宣言したときの再生の残差（結合軌道との差）。未宣言経路の検出に使う
            resid.append(fast_dev(R, tr, ua1, ma1, traj[:, 0], U[0], MASK[0], ub)[0])
        rec["R2_single"] = dict(zip(names, single))
        rec["R2_resid_only"] = dict(zip(names, resid))
        rec["R2_nonadditivity"] = (rec["D_mediated"] - sum(single)) / max(rec["D_mediated"], 1e-12)
    # R3 準静的再生（一部の抽出のみ）：各時刻の環境に対する細胞の定常応答
    if seed < N_R3 and d_coupled > 1e-6:
        idx = np.unique(np.round(np.geomspace(2, len(t) - 1, 12)).astype(int))
        worst = 0.0
        tols, _ = R.tol(0, ub)
        o_c = m.observe(traj[:, 0], U[0], MASK[0], 0)
        y0 = traj[0, 1].copy()
        for it in idx:
            val = Ec[it]
            tr = R.run_clamped(0, ub, cidx, np.array([0.0, 30000.0]), np.stack([val, val]), y0=y0,
                               t=np.array([0.0, 30000.0]), keep=True)["traj"]
            o_q = m.observe(tr[-1:], ua1, ma1, 0)
            for l in FAST:
                worst = max(worst, float(np.max(np.abs(o_q[l][1][0] - o_c[l][1][it]) / tols[l])))
        rec["R3_dev"] = worst
        rec["R3_rel"] = worst / d_coupled
    rec["nruns"] = R.nruns
    return rec


def sign3(z, rel=0.02, absmin=1e-3):
    z = np.asarray(z, float)
    thr = max(absmin, rel * np.max(np.abs(z)))
    return tuple(int(np.sign(x)) if abs(x) >= thr else 0 for x in z)


def classify(rows):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import confusion_matrix
    expected = {"COMP": (0, 0, -1), "INHIB": (1, 0, -1), "KILL": (1, 1, -1), "FEED": (0, 0, 1)}
    out = {}
    # 規則ベース（事前登録した符号パターン）：4 クラス
    for which in ("triple_static", "triple_inv"):
        hit = tot = 0
        table = {}
        for r in rows:
            sg = sign3(r[which])
            table.setdefault(r["mech"], {}).setdefault(str(sg), 0)
            table[r["mech"]][str(sg)] += 1
            if r["mech"] in expected:
                pred = [k for k, v in expected.items() if v == sg]
                tot += 1
                hit += int(len(pred) == 1 and pred[0] == r["mech"])
        out[which] = dict(sign_table=table, four_class_accuracy=ms.wilson(hit, tot))
    # 交差検証つき分類（7 クラス、化学種そのものの観測量は使わない）
    keys = sorted(k for k in rows[0]["profile"] if (":zT" in k or ":zext" in k) and ":chem:" not in k and ":env:Nsh" not in k)
    X = np.array([[np.sign(r["profile"].get(k, 0.0)) * np.log10(1e-12 + abs(r["profile"].get(k, 0.0))) + 12 * np.sign(r["profile"].get(k, 0.0)) for k in keys] for r in rows])
    X = np.nan_to_num(X, posinf=20, neginf=-20)
    y = np.array([MECHS.index(r["mech"]) for r in rows])
    clf = RandomForestClassifier(n_estimators=300, random_state=0)
    pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    out["cv7_accuracy"] = ms.wilson(int((pred == y).sum()), len(y))
    out["cv7_confusion"] = confusion_matrix(y, pred).tolist()
    out["cv7_labels"] = list(MECHS)
    # 静的プロファイルのみ（定常だけで区別できるか）
    ks = [k for k in keys if k.startswith("static") and ":zT" in k]
    Xs = X[:, [keys.index(k) for k in ks]]
    pred = cross_val_predict(clf, Xs, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    out["cv7_static_only_accuracy"] = ms.wilson(int((pred == y).sum()), len(y))
    out["cv7_static_only_confusion"] = confusion_matrix(y, pred).tolist()
    return out


def main():
    tm = Timer()
    rows = pmap(job, [(mech, s) for mech in MECHS for s in range(NDRAW)], batch=2)
    print("runs done", tm(), sum(r["nruns"] for r in rows), flush=True)
    res = dict(classification=classify(rows), by_mech={})
    for mech in MECHS:
        rr = [r for r in rows if r["mech"] == mech]
        act = [r for r in rr if r["d_fast"] > 1e-6]
        d = dict(n=len(rr), n_active=len(act),
                 median_triple_static=np.median([r["triple_static"] for r in rr], axis=0),
                 mediation_holds=ms.wilson(sum(r["mediation_holds"] for r in act), len(act)),
                 kappa_quantiles=np.quantile([r["kappa_tight"] for r in act if np.isfinite(r["kappa_tight"])] or [np.nan], [0.05, 0.5, 0.95]),
                 D_direct_over_dfast=np.quantile([r["D_direct"] / r["d_fast"] for r in act] or [np.nan], [0.05, 0.5, 0.95]),
                 prop5_err_max=max(r["prop5_err"] for r in rr),
                 first_passage_order=_order(rr))
        und = [r for r in act if "undeclared_detected" in r]
        if und:
            d["undeclared_detected"] = ms.wilson(sum(r["undeclared_detected"] for r in und), len(und))
            d["R2_nonadditivity_quantiles"] = np.quantile([r["R2_nonadditivity"] for r in und], [0.05, 0.5, 0.95])
        r3 = [r["R3_rel"] for r in rr if "R3_rel" in r]
        if r3:
            d["R3_rel_quantiles"] = np.quantile(r3, [0.05, 0.5, 0.95]); d["n_R3"] = len(r3)
        res["by_mech"][mech] = d
        print(mech, {k: (v if not isinstance(v, np.ndarray) else np.round(v, 4).tolist()) for k, v in d.items()}, flush=True)
    res["rows"] = [{k: v for k, v in r.items() if k != "profile"} for r in rows]
    # 分類の再評価（R_classify.py）に使う特徴量を別ファイルに残す
    save("profiles", [dict(mech=r["mech"], seed=r["seed"], profile=r["profile"]) for r in rows], sub="E3")
    res["nruns"] = int(sum(r["nruns"] for r in rows))
    res["runtime_s"] = tm()
    save("E3", res)
    print(res["classification"]["triple_static"]["four_class_accuracy"], res["classification"]["cv7_accuracy"], "done", tm())


def _order(rr):
    """theta=0.5 の初通過が最も早い階層の頻度（侵入実行）。"""
    cnt = {}
    for r in rr:
        fp = {k.split(":")[1]: v for k, v in r["profile"].items() if k.startswith("inv:") and k.endswith("fp0.5")}
        fin = {k: v for k, v in fp.items() if np.isfinite(v)}
        key = min(fin, key=fin.get) if fin else "none"
        cnt[key] = cnt.get(key, 0) + 1
    return cnt


if __name__ == "__main__":
    main()
