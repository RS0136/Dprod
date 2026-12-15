"""E4（多体）：設計例、無作為群集、合成的認証（予算）、帰属。Tier 0。"""
from __future__ import annotations

import itertools
import sys

import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.graph import structurally_zero
from dprod.models import tier0
from dprod.models.tier0 import K_DIL, MU0, Tier0Model, make_par
from dprod.protocols import PHYS, Runner

ULO, UHI, UNOM = 0.5, 2.0, 1.0
NCOMM = dict([(2, 500), (3, 500), (4, 500), (5, 400), (6, 250)])
PROB = dict(leak=0.15, sens=0.10, conv=0.08, detox=0.08, feed=0.08, prod=0.6)


# 設計例の活動範囲（宣言）。緩衝・中和は「単独では緩衝内／外」の設計が成り立つ範囲に限る。
RANGES = dict(buffer=([0.0, 0.5, 0.5], [0.0, 1.3, 1.3]), neutralise=([0.0, 0.9, 0.9], [0.0, 1.1, 1.1]))


# ---------------------------------------------------------------- (a) 設計例
def coalition_table(model, recv, others, u_lo, u_hi, u_nom, prot, runner_kw=None, levels=None):
    """受け手 recv の連合関数 v(C)（C は others の部分集合）。活動の頂点（低・公称・高）の最大。"""
    R = Runner(model, **(runner_kw or {}))
    v = {frozenset(): 0.0}
    vl = {}
    for C in ms.subsets(others):
        if not C:
            continue
        idx = [recv] + sorted(C)
        best = 0.0
        bestl = {}
        for vert in itertools.product(*[(u_lo[j], u_nom[j], u_hi[j]) for j in idx]):
            u = np.array(u_nom, float); u[idx] = vert
            if prot == "I":
                r = R.run_I(tuple(idx), u, np.array(u_nom, float), receivers=(recv,))[recv]
            else:
                r = R.run_II(recv, sorted(C), u)
            for l, x in r["levels"].items():
                if levels is None or l in levels:
                    bestl[l] = max(bestl.get(l, 0.0), x["d"])
            best = max(best, max(x["d"] for l, x in r["levels"].items() if levels is None or l in levels))
        v[C] = best
        vl[C] = bestl
    return v, vl


def acid_pair(base=False, beta=1.0, KI=0.5):
    """緩衝の枯渇（酸産生者 2 体）または酸と塩基の中和。受け手 B=0。Q0=酸、Q1=塩基。"""
    p = make_par(3, 3, 2)
    p["Rin"][0] = 2.0
    p["mu0"][0] = MU0; p["ess"][0, 0] = 1; p["K"][0, 0] = 0.05; p["c"][0, 0] = 2.0; p["KI"][0, 0] = KI
    tier0._add_v1_sender(p, 1, 1); tier0._add_v1_sender(p, 2, 2)
    NA = tier0.xeno_density()
    y = 0.7 * beta * K_DIL / NA            # 1 体・公称活動で酸の総量 = 0.7 beta（緩衝内）
    p["produ"][1, 0] = y
    if base:
        p["produ"][1, 0] = 2.0 * beta * K_DIL / NA     # A 単独で緩衝を超える
        p["produ"][2, 1] = 2.0 * beta * K_DIL / NA     # C の塩基が中和する
        p["acid"][:4] = [0, 1, beta, 1e-3]
    else:
        p["produ"][2, 0] = y
        p["acid"][:4] = [0, -1, beta, 1e-3]
    p["capact"][1] = 0; p["capact"][2] = 0
    return Tier0Model(p, names=["B", "A", "C"])


def design_examples():
    out = {}
    nom3 = [0.0, 1.0, 1.0]
    lo3, hi3 = [0.0, 0.5, 0.5], [0.0, 2.0, 2.0]
    # 1) 加法的な枯渇：PM1 の同じ送り手 1〜4 体
    add = {}
    for eps in (0.002, 0.01):
        rows = []
        for ns in (1, 2, 3, 4):
            m = tier0.pm1(eps, n_senders=ns)
            R = Runner(m, nt=1201)
            u0 = np.array([0.2] + [1.0] * ns)
            stat = R.run_I(tuple(range(ns + 1)), u0, u0, receivers=(0,))[0]
            uhi = np.array([0.2] + [8.0] * ns)
            dyn = R.run_I(tuple(range(ns + 1)), uhi, u0, receivers=(0,))[0]
            rows.append(dict(n_senders=ns, static={l: x["d"] for l, x in stat["levels"].items()},
                             step_all_to_8={l: x["d"] for l, x in dyn["levels"].items()}))
        s1 = rows[0]["static"]["pop"]
        for r in rows:
            r["static_pop_over_single"] = r["static"]["pop"] / s1
            r["dyn_over_single"] = {l: (r["step_all_to_8"][l] - r["static"][l]) / (rows[0]["step_all_to_8"][l] - rows[0]["static"][l])
                                    for l in ("env", "cell", "pop")}
        add[f"eps{eps}"] = rows
    out["additive"] = add
    # 2)〜5) 3 体の設計例
    designs = dict(relay=tier0.pm3_relay(), detox=tier0.pm3_detox(), buffer=acid_pair(False), neutralise=acid_pair(True))
    for name, m in designs.items():
        d = {}
        for prot in ("I", "II"):
            lo, hi = RANGES.get(name, (lo3, hi3))
            v, vl = coalition_table(m, 0, [1, 2], lo, hi, nom3, prot, dict(nt=1201))
            # 公称活動のみの値
            Rn = Runner(m, nt=1201)
            vn = {}
            for C in ms.subsets([1, 2]):
                if not C:
                    continue
                idx = [0] + sorted(C)
                u = np.array(nom3)
                r = Rn.run_I(tuple(idx), u, u, receivers=(0,))[0] if prot == "I" else Rn.run_II(0, sorted(C), u)
                vn["".join(m.names[j] for j in sorted(C))] = {l: x["d"] for l, x in r["levels"].items()}
                vn["".join(m.names[j] for j in sorted(C))]["zT_pop"] = float(r["levels"]["pop"]["zT"][0])
            cs = ms.coalition_summary(v, [1, 2])
            d[prot] = dict(v={"".join(m.names[j] for j in sorted(C)) or "empty": x for C, x in v.items()},
                           by_level={"".join(m.names[j] for j in sorted(C)): x for C, x in vl.items()},
                           nominal=vn, full=cs["full"], her=cs["her"], gap=cs["gap"],
                           shapley={m.names[j]: x for j, x in cs["shapley"].items()},
                           mobius_abs_by_order=cs["mobius_abs_by_order"])
        Rg = Runner(m)
        d["structural_zero"] = {"A->B": structurally_zero(m, 0, [1], nom3), "C->B": structurally_zero(m, 0, [2], nom3),
                                "AC->B": structurally_zero(m, 0, [1, 2], nom3)}
        out[name] = d
    return out


# ---------------------------------------------------------------- (b) 無作為群集
def random_community(N, seed, kind="mixed", rule=None):
    """機構ライブラリから構成した N 員の群集。全員が私有ニッチ（資源 i）で増殖し、活動 u は
    モジュール（漏れ・分泌・変換・解毒・給餌）の強さに掛かる（本人の増殖には無コスト）。
    化学種：Q_i = 員 i の産物、Q_{N+c} = 員 c が他員の産物から作る変換産物。"""
    rng = np.random.default_rng(seed)
    p = make_par(N, N, 2 * N)
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    meta = dict(leak=[], sens=[], conv=[], detox=[], feed=[], prod=[])
    for i in range(N):
        p["Rin"][i] = 2.0
        p["mu0"][i] = MU0 * rng.uniform(0.7, 1.4); p["ess"][i, i] = 1; p["K"][i, i] = 0.05; p["c"][i, i] = 2.0
        p["capact"][i] = 1
    Nst = np.array([0.5 * (2.0 - 0.05 * K_DIL / (p["mu0"][i] - K_DIL)) for i in range(N)])
    P = dict(PROB) if kind == "mixed" else dict(leak=0.5, sens=0, conv=0, detox=0, feed=0, prod=0)
    # rule：生成規則の変更（感度解析）。既定値では乱数列も結果も元のまま。
    rule = rule or {}
    P.update({k: v for k, v in rule.items() if k in P})
    conv_sens_p = rule.get("conv_sens", 0.5)          # 変換産物に他の各員が感受性を持つ確率
    conv_KI = rule.get("conv_KI", (3.0, 100.0))       # その K_I の範囲（一次産物は 10〜300）
    for i in range(N):
        if rng.random() < P["prod"]:
            p["produ"][i, i] = K_DIL / Nst[i]            # u=1 で濃度 1
            meta["prod"].append(i)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if rng.random() < P["leak"]:
                eps = lu(0.002, 0.08)
                p["cap"][i, j] = eps * 0.02 * Nst[j] / Nst[i]; p["Kp"][i, j] = 0.05
                meta["leak"].append((i, j, eps))
            if i in meta["prod"] and rng.random() < P["sens"]:
                p["KI"][j, i] = lu(10, 300); meta["sens"].append((i, j))
            if j in meta["prod"] and rng.random() < P["conv"]:
                p["deg"][i, j] = K_DIL * lu(0.2, 2.0) / Nst[i]; p["Kdeg"][i, j] = 1.0
                p["convto"][i, j] = N + i; p["convy"][i, j] = 1.0
                meta["conv"].append((i, j))
            elif j in meta["prod"] and rng.random() < P["detox"]:
                p["deg"][i, j] = K_DIL * lu(0.5, 5.0) / Nst[i]; p["Kdeg"][i, j] = 1.0
                meta["detox"].append((i, j))
            if rng.random() < P["feed"]:
                p["prodR"][i, j] = lu(0.005, 0.05) * K_DIL * 2.0 / Nst[i]
                meta["feed"].append((i, j))
    for (c, j) in meta["conv"]:
        for r in range(N):
            if r != c and rng.random() < conv_sens_p:
                p["KI"][r, N + c] = lu(conv_KI[0], conv_KI[1])
    return p, meta, Nst


def eval_community(N, seed, kind="mixed", protocols=("I", "II"), knock=None, rule=None):
    """全部分群集 × 活動の頂点（低・高）× プロトコルで連合関数 v_i(C) を求める。"""
    p, meta, Nst = random_community(N, seed, kind, rule)
    if knock:
        _knock(p, knock, N)
    m = Tier0Model(p, seed=1.0)
    R = Runner(m, nt=301, rtol=1e-8, atol=1e-11, const_alone=True)
    u0 = np.full(N, UNOM)
    members = list(range(N))
    V = {prot: {sc: {i: {frozenset(): 0.0} for i in members} for sc in ("full", "phys")} for prot in protocols}
    arg = {}
    for k in range(2, N + 1):
        for S in itertools.combinations(members, k):
            for vert in itertools.product((ULO, UHI), repeat=k):
                u = u0.copy(); u[list(S)] = vert
                if "I" in protocols:
                    res = R.run_I(S, u, u0)
                    for i in S:
                        C = frozenset(S) - {i}
                        r = res[i]
                        for sc, val in (("full", r["D"]), ("phys", r["D_phys"])):
                            if val > V["I"][sc][i].get(C, -1):
                                V["I"][sc][i][C] = val
                                if sc == "full" and k == N:
                                    arg[("I", i)] = (vert, max(r["levels"], key=lambda l: r["levels"][l]["d"]))
                if "II" in protocols:
                    for i in S:
                        C = frozenset(S) - {i}
                        r = R.run_II(i, sorted(C), u)
                        for sc, val in (("full", r["D"]), ("phys", r["D_phys"])):
                            if val > V["II"][sc][i].get(C, -1):
                                V["II"][sc][i][C] = val
    out = dict(N=N, seed=seed, nruns=R.nruns, meta={k: len(v) for k, v in meta.items()})
    for prot in protocols:
        for sc in ("full", "phys"):
            v = V[prot][sc]
            pair = max(v[i][frozenset([j])] for i in members for j in members if i != j)
            full = max(v[i][frozenset(members) - {i}] for i in members)
            her = max(max(v[i].values()) for i in members)
            # 受け手別の合成量
            mob_order = np.zeros(N)
            gaps, sums = [], []
            for i in members:
                others = [j for j in members if j != i]
                cs = ms.coalition_summary(v[i], others)
                for o, x in cs["mobius_abs_by_order"].items():
                    if o >= 1:
                        mob_order[o] += x
                gaps.append(cs["gap"]); sums.append(cs["full"] - cs["pair_sum"])
            out[f"{prot}_{sc}"] = dict(pair_max=pair, full=full, her=her, gap_max=max(gaps),
                                       full_minus_pairsum_max=max(sums), mobius_abs_by_order=mob_order[1:].tolist())
    out["v_I_full"] = {i: {tuple(sorted(C)): x for C, x in V[protocols[0]]["full"][i].items()} for i in members} if N <= 3 else None
    return out, V, (p, meta, Nst)


def _knock(p, cls, N):
    if cls == "leak":
        for i in range(N):
            for j in range(N):
                if i != j:
                    p["cap"][i, j] = 0.0
    elif cls == "conv":
        p["convto"][:] = -1
        p["deg"][p["convy"] > 0] = 0.0
    elif cls == "detox":
        p["deg"][p["convy"] == 0] = 0.0
    elif cls == "feed":
        p["prodR"][:] = 0.0
    elif cls == "sens":
        p["KI"][:, :N] = np.inf


def community_job(N, seed, rule=None):
    out, V, (p, meta, Nst) = eval_community(N, seed, rule=rule)
    # (c) 予算認証
    out["budget"] = budget_certificate(p, meta, Nst, N)
    for prot in ("I", "II"):
        vv = V[prot]["full"]
        out["budget"][f"actual_{prot}"] = [vv[i][frozenset(range(N)) - {i}] for i in range(N)]
    # (d) 失敗の機構分類：ペアは全て許容内で全体が許容外、または全体は許容内で部分集合が許容外
    f = out["I_full"]
    out["failure_class"] = None
    if (f["pair_max"] <= 1 < f["full"]) or (f["full"] <= 1 < f["her"]):
        key = "full" if f["pair_max"] <= 1 < f["full"] else "her"
        fixes = []
        for cls in ("leak", "sens", "conv", "detox", "feed"):
            if out["meta"][cls if cls != "sens" else "sens"] == 0:
                continue
            o2, _, _ = eval_community(N, seed, protocols=("I",), knock=cls, rule=rule)
            g = o2["I_full"]
            ok = (g["full"] <= 1) if key == "full" else not (g["full"] <= 1 < g["her"])
            if ok:
                fixes.append(cls)
        out["failure_class"] = dict(kind="non_composable" if key == "full" else "non_heritable", fixed_by=fixes)
    return out


def budget_certificate(p, meta, Nst, N):
    """単独で測った足跡と感受性から予算 sum_j b_{j->i} を作る（6.6 節）。

    資源経路：F_j^max = 員 j が受け手の単独環境 R_i* で取る（または足す）最大流束。
              F_cal_i = 受け手単独に一定の流束を足して全階層の D が 1 に達する流束（給餌濃度のステップで実現）。
    化学経路：c_j^max = 員 j 単独・最大活動での定常濃度。c_cal = 受け手単独でその濃度に固定して D が 1 に達する値。
    構造的前提：送り手の足跡が他の送り手に依らない（送り手の資源への給餌なし、受け手が読む変換産物なし）。"""
    k = K_DIL
    b = np.zeros((N, N))
    pre = np.ones(N, bool)
    m_full = Tier0Model(p, seed=1.0)
    R = Runner(m_full, nt=301, rtol=1e-8, atol=1e-11)
    # 侵入時のブルーム：供給一致の単独容器には送り手の私有基質が未消費で残る（A3）ので、
    # 侵入した送り手は一時的に単独定常より増える。新鮮な培地に単独密度で入れたときの最大密度比（単独で測れる）。
    bloom = np.ones(N)
    for j in range(N):
        y0 = m_full.empty_world(); m_full.transplant(y0, R.alone_ss(j, UNOM), j, 1.0)
        u = np.zeros(N); u[j] = UNOM
        mask = np.zeros(N, np.int64); mask[j] = 1
        tr = R.integrate(y0[None, :], u[None, :], mask[None, :], R.t)[:, 0]
        bloom[j] = float(m_full.density(tr, j).max() / m_full.density(y0, j))
    bb = np.zeros((N, N))
    for i in range(N):
        yss = R.alone_ss(i, UNOM)
        Rst = yss[i]
        # 受け手 i の流束較正（下げる方向と上げる方向）
        fcal = {}
        for sgn in (-1, +1):
            def D_of(F, sgn=sgn):
                p2 = {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in p.items()}
                p2["Rin"][i] = p["Rin"][i] + sgn * F / k
                m2 = Tier0Model(p2, seed=1.0)
                R2 = Runner(m2, nt=301, rtol=1e-8, atol=1e-11)
                u = np.zeros(N); u[i] = UNOM
                mask = np.zeros(N, np.int64); mask[i] = 1
                tr = R2.integrate(yss[None, :], u[None, :], mask[None, :], R2.t)[:, 0]
                r = R.score(i, tr, u, mask, np.broadcast_to(yss, tr.shape), UNOM)
                return max(x["d"] for l, x in r["levels"].items() if l != "chem")
            lo, hi = 0.0, k * (p["Rin"][i] - Rst) * 0.999
            if D_of(hi) <= 1:
                fcal[sgn] = np.inf
            else:
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    if D_of(mid) <= 1:
                        lo = mid
                    else:
                        hi = mid
                fcal[sgn] = lo
        qs = [q for q in range(2 * N) if m_full.reads_Q[i, q]]
        ccal = {}
        for q in qs:
            try:
                ccal[q] = R.tcal(i, UNOM, f"Q{q}", levels=("env", "chem", "cell", "pop"), nit=14)
            except Exception:
                ccal[q] = np.inf
        for j in range(N):
            if j == i:
                continue
            tot = 0.0
            if p["cap"][j, i] > 0:
                F = Nst[j] * p["cap"][j, i] * UHI * Rst / (p["Kp"][j, i] + Rst)
                tot += F / fcal[-1]
            if p["prodR"][j, i] > 0:
                tot += Nst[j] * p["prodR"][j, i] * UHI / fcal[+1]
            for q in qs:
                if q == j and p["produ"][j, j] > 0:
                    tot += (p["produ"][j, j] * UHI * Nst[j] / k) / ccal[q]
                if q == N + j:
                    pre[i] = False                      # 変換産物は送り手単独では測れない
            b[i, j] = tot
            bb[i, j] = tot * bloom[j]
        # 送り手の足跡が他員に依存する経路（送り手の資源への給餌・漏れ・阻害）は安全側かどうかで区別：給餌のみ危険
        for (a, c) in meta["feed"]:
            if c != i and (p["cap"][c, i] > 0 or p["prodR"][c, i] > 0 or (c in meta["prod"] and np.isfinite(p["KI"][i, c]))):
                pre[i] = False
    return dict(b_sum=b.sum(axis=1).tolist(), b_sum_bloom=bb.sum(axis=1).tolist(), precondition=pre.tolist(), bloom=bloom.tolist())


# ---------------------------------------------------------------- 加法型の臨界サイズ
def nstar_job(seed, nmax=24):
    """受け手 1 + 漏れのある送り手を 1 体ずつ足し、D(S)>1 となる最初のサイズ N*（H4c）。"""
    rng = np.random.default_rng(10_000 + seed)
    center = np.exp(rng.uniform(np.log(0.0006), np.log(0.004)))
    eps = center * np.exp(rng.normal(0, 0.3, nmax))
    dpair = []
    for j in range(4):   # ペアの D は最初の 4 体で見積もる（全員を測る必要はない）
        dpair.append(_additive_D(eps[j:j + 1]))
    Dn = None
    nstar = None
    for ns in range(1, nmax + 1):
        Dn = _additive_D(eps[:ns])
        if Dn > 1:
            nstar = ns          # 定義：受け手が初めて許容外になる相手（送り手）の数
            break
    mean_pair = float(np.mean(dpair))
    return dict(seed=seed, mean_pair=mean_pair, pred=int(np.floor(1 / mean_pair)), nstar=nstar,
                mean_pair_all=None)


def _additive_D(eps):
    ns = len(eps)
    p = make_par(1 + ns, 1 + ns, 0)
    p["Rin"][0] = 2.0
    p["mu0"][0] = MU0; p["ess"][0, 0] = 1; p["K"][0, 0] = 0.05; p["c"][0, 0] = 2.0
    for j, e in enumerate(eps):
        tier0._add_v1_sender(p, 1 + j, 1 + j, eps_on=(0, 0.05), eps=float(e), grow_on_leak=False)
    m = Tier0Model(p)
    R = Runner(m, nt=301, rtol=1e-8, atol=1e-11, const_alone=True)
    u0 = np.array([0.0] + [1.0] * ns)
    best = 0.0
    for uh in (0.5, 2.0):
        u = np.array([0.0] + [uh] * ns)
        r = R.run_I(tuple(range(1 + ns)), u, u0, receivers=(0,))[0]
        best = max(best, r["D"])
    return best


def aggregate(rows, N):
    out = dict(N=N, n=len(rows))
    for prot in ("I", "II"):
        for sc in ("full", "phys"):
            key = f"{prot}_{sc}"
            pair = np.array([r[key]["pair_max"] for r in rows]); full = np.array([r[key]["full"] for r in rows])
            her = np.array([r[key]["her"] for r in rows])
            a = pair <= 1
            c = full <= 1
            out[key] = dict(
                n_pairs_ok=int(a.sum()), P_full_gt1_given_pairs_ok=ms.wilson(int((full[a] > 1).sum()), int(a.sum())),
                n_full_ok=int(c.sum()), P_her_gt1_given_full_ok=ms.wilson(int((her[c] > 1).sum()), int(c.sum())),
                P_full_gt1=ms.wilson(int((full > 1).sum()), len(rows)),
                median_full=float(np.median(np.where(np.isfinite(full), full, 1e6))),
                mobius_order_share=(np.sum([r[key]["mobius_abs_by_order"] for r in rows], axis=0) /
                                    max(1e-300, np.sum([r[key]["mobius_abs_by_order"] for r in rows]))).tolist(),
                frac_superadditive=float(np.mean([r[key]["full_minus_pairsum_max"] > 1e-6 for r in rows])))
    # 予算認証（受け手単位）
    for prot in ("I", "II"):
        pre = np.concatenate([r["budget"]["precondition"] for r in rows])
        act = np.concatenate([r["budget"][f"actual_{prot}"] for r in rows])
        d = dict(n_receivers=len(act), n_actual_ok=int((act <= 1).sum()))
        for name, key in (("steady_footprint", "b_sum"), ("bloom_footprint", "b_sum_bloom")):
            bs = np.concatenate([r["budget"][key] for r in rows])
            for pname, sel in (("naive", bs <= 1), ("with_precondition", (bs <= 1) & pre)):
                d[f"{name}_{pname}"] = dict(
                    n_certified=int(sel.sum()), false_safe=int((act[sel] > 1).sum()),
                    max_actual_when_certified=float(act[sel].max()) if sel.any() else None,
                    conservatism=ms.wilson(int(((act <= 1) & ~sel).sum()), int((act <= 1).sum())))
        out[f"budget_{prot}"] = d
    fc = [r["failure_class"] for r in rows if r["failure_class"]]
    cls = {}
    for f in fc:
        k = f["kind"] + ":" + ("+".join(f["fixed_by"]) or "none")
        cls[k] = cls.get(k, 0) + 1
    out["failure_classes"] = cls
    out["nruns"] = int(sum(r["nruns"] for r in rows))
    return out


def main():
    tm = Timer()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    if which in ("all", "a"):
        res["design_examples"] = design_examples()
        save("design_examples", res["design_examples"], sub="E4")
        print("design examples", tm(), flush=True)
        for k in ("relay", "detox", "buffer", "neutralise"):
            d = res["design_examples"][k]
            print(k, {pr: {kk: float('%.3g' % vv) for kk, vv in d[pr]["v"].items()} for pr in ("I", "II")}, d["structural_zero"], flush=True)
    if which in ("all", "c"):
        rows = pmap(nstar_job, list(range(200)))
        ok = [r for r in rows if r["nstar"] is not None]
        hit = sum(abs(r["nstar"] - r["pred"]) <= 1 for r in ok)
        res["nstar"] = dict(n=len(rows), n_reached=len(ok), within_pm1=ms.wilson(hit, len(ok)),
                            diff_hist={int(d): int(sum((r["nstar"] - r["pred"]) == d for r in ok)) for d in range(-6, 7)},
                            rows=rows)
        save("nstar", res["nstar"], sub="E4")
        print("N*", res["nstar"]["within_pm1"], res["nstar"]["diff_hist"], tm(), flush=True)
    if which in ("all", "b"):
        agg = {}
        for N, ncomm in NCOMM.items():
            rows = pmap(community_job, [(N, s) for s in range(ncomm)], batch=1)
            agg[N] = aggregate(rows, N)
            save(f"communities_N{N}", dict(aggregate=agg[N], rows=[{k: v for k, v in r.items() if k != "v_I_full"} for r in rows]), sub="E4")
            a = agg[N]
            print(N, "I_full", a["I_full"]["P_full_gt1_given_pairs_ok"], a["I_full"]["P_her_gt1_given_full_ok"],
                  "II_full", a["II_full"]["P_full_gt1_given_pairs_ok"], "budget", {k: (v["n_certified"], v["false_safe"]) for k, v in a["budget_I"].items() if isinstance(v, dict)}, {k: (v["n_certified"], v["false_safe"]) for k, v in a["budget_II"].items() if isinstance(v, dict)}, a["failure_classes"], "runs", a["nruns"], tm(), flush=True)
        res["random"] = agg
        save("random_aggregate", agg, sub="E4")
    print("done", tm())


if __name__ == "__main__":
    main()
