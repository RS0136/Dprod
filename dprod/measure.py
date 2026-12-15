"""偏差場、4 層分解、有限の付随量、連合関数、Shapley（定義 v2.1）。

すべて NumPy のみ。スコア行列 s[iA, iB] は活動格子上の点ごとの偏差 d(u_A, u_B)。
破綻は np.inf で表す。
"""
from __future__ import annotations

import itertools
import math

import numpy as np

INF = np.inf


# ---------------------------------------------------------------- 偏差場
def deviation_field(yc, ya, delta):
    """z = (y_c - y_a) / delta。yc, ya: (nt, nk)、delta: (nk,)。"""
    return (np.asarray(yc) - np.asarray(ya)) / np.asarray(delta)


def pointwise_score(z, t=None, tau=None):
    """d = sup_t max_k |z|。tau（破綻時刻）が与えられ有限なら inf と破綻前プロファイルを返す。"""
    s = np.abs(z)
    if tau is not None and np.isfinite(tau):
        pre = s[t < tau]
        return INF, (float(pre.max()) if pre.size else 0.0)
    m = float(s.max()) if s.size else 0.0
    return m, m


def first_passage(z, t, theta):
    """|z| が theta を初めて超える時刻（観測量の max）。超えなければ inf。"""
    s = np.abs(z)
    if s.ndim == 2:
        s = s.max(axis=1)
    idx = np.nonzero(s > theta)[0]
    return float(t[idx[0]]) if idx.size else INF


def breakdown_time(nc, na, t, frac=0.01):
    """密度が単独の frac 未満になる最初の時刻。"""
    idx = np.nonzero(nc < frac * na)[0]
    return float(t[idx[0]]) if idx.size else INF


# ---------------------------------------------------------------- 4 層分解
def four_layer(s, i0, j0):
    """格子スコア s[iA,iB]、公称点 (i0,j0) から M0, MA, MB, MAB と成分。"""
    s = np.asarray(s, float)
    M0 = s[i0, j0]
    MA = s[:, j0].max()
    MB = s[i0, :].max()
    MAB = s.max()
    out = dict(M0=M0, MA=MA, MB=MB, MAB=MAB)
    if np.isfinite(MAB):
        out.update(D_stat=M0, D_A=MA - M0, D_B=MB - M0, D_x=MAB - max(MA, MB))
        out["xi"] = MAB * M0 / (MA * MB) if MA > 0 and MB > 0 and M0 > 0 else np.nan
    else:
        out.update(D_stat=M0, D_A=MA - M0 if np.isfinite(MA) else INF,
                   D_B=MB - M0 if np.isfinite(MB) else INF,
                   D_x=0.0 if not np.isfinite(max(MA, MB)) else INF, xi=np.nan)
    ia, ib = np.unravel_index(np.nanargmax(np.where(np.isfinite(s), s, -1)), s.shape)
    out["argmax"] = (int(ia), int(ib))
    return out


def telescoping_ok(f):
    """恒等式 M_AB = D_stat + max(D_A, D_B) + D_x。"""
    if not np.isfinite(f["MAB"]):
        return True
    return abs(f["MAB"] - (f["D_stat"] + max(f["D_A"], f["D_B"]) + f["D_x"])) <= 1e-12 * max(1, f["MAB"])


def rank1_fraction(s):
    """rho_1 = sigma_1^2 / sum sigma_i^2（有限部分のみ。inf は最大有限値で置換）。"""
    s = np.asarray(s, float)
    if not np.isfinite(s).all():
        s = np.where(np.isfinite(s), s, np.nanmax(np.where(np.isfinite(s), s, np.nan)))
    sv = np.linalg.svd(s, compute_uv=False)
    tot = (sv ** 2).sum()
    return float(sv[0] ** 2 / tot) if tot > 0 else np.nan


def anova_log(s, floor=1e-12):
    """log s の 2 元分散分解（主効果 A、主効果 B、交互作用）の分率。"""
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    L = np.log(np.maximum(np.where(ok, s, np.nan), floor))
    if np.isnan(L).any():
        L = np.where(np.isnan(L), np.nanmax(L), L)
    g = L.mean()
    a = L.mean(axis=1, keepdims=True) - g
    b = L.mean(axis=0, keepdims=True) - g
    r = L - g - a - b
    ssa, ssb, ssr = (a ** 2).sum() * L.shape[1], (b ** 2).sum() * L.shape[0], (r ** 2).sum()
    tot = ssa + ssb + ssr
    if tot <= 0:
        return dict(A=np.nan, B=np.nan, AxB=np.nan)
    return dict(A=float(ssa / tot), B=float(ssb / tot), AxB=float(ssr / tot))


def xi_in_box(s, i0, j0, cap=1.0):
    """M_AB<=cap となる公称点まわりの最大の入れ子箱での xi と rho1（線形応答域の判定用）。

    公称点から格子を 1 層ずつ広げ、箱内 sup が cap を超えない最大の箱を使う。"""
    s = np.asarray(s, float)
    nA, nB = s.shape
    best = None
    for lam in range(1, max(nA, nB) + 1):
        a0, a1 = max(0, i0 - lam), min(nA - 1, i0 + lam)
        b0, b1 = max(0, j0 - lam), min(nB - 1, j0 + lam)
        sub = s[a0:a1 + 1, b0:b1 + 1]
        if not np.isfinite(sub).all() or sub.max() > cap:
            break
        best = (a0, a1, b0, b1)
        if a0 == 0 and a1 == nA - 1 and b0 == 0 and b1 == nB - 1:
            break
    if best is None:
        return None
    a0, a1, b0, b1 = best
    sub = s[a0:a1 + 1, b0:b1 + 1]
    f = four_layer(sub, i0 - a0, j0 - b0)
    f["rho1"] = rank1_fraction(sub)
    f["box"] = best
    return f


# ---------------------------------------------------------------- 有限の付随量
def finite_companions(s, uA, uB, i0, j0, nlam=201):
    """nu_1, 破綻割合, lambda_1, lambda_inf（格子上の双線形補間で D(lambda) を評価）。"""
    from scipy.interpolate import RegularGridInterpolator
    s = np.asarray(s, float)
    fin = np.isfinite(s)
    big = 1e6
    sf = np.where(fin, s, big)
    itp = RegularGridInterpolator((uA, uB), sf, method="linear")
    a0, b0 = uA[i0], uB[j0]
    lams = np.linspace(0, 1, nlam)
    D = np.empty(nlam)
    m = 41
    for q, lam in enumerate(lams):
        a = np.linspace(a0 + lam * (uA[0] - a0), a0 + lam * (uA[-1] - a0), m)
        b = np.linspace(b0 + lam * (uB[0] - b0), b0 + lam * (uB[-1] - b0), m)
        A, B = np.meshgrid(a, b, indexing="ij")
        D[q] = itp(np.stack([A.ravel(), B.ravel()], axis=1)).max()
    D = np.maximum.accumulate(D)
    lam1 = float(lams[D <= 1.0][-1]) if (D <= 1.0).any() else 0.0
    laminf = float(lams[D < big / 2][-1]) if (D < big / 2).any() else 0.0
    # 面積分率（台形格子の重み）
    wa = np.gradient(np.asarray(uA, float)); wb = np.gradient(np.asarray(uB, float))
    W = np.outer(wa, wb); W /= W.sum()
    return dict(nu1=float(W[(s <= 1.0)].sum()), frac_breakdown=float(W[~fin].sum()),
                lambda1=lam1, lambda_inf=laminf, D_of_lambda=(lams, D))


def pareto_boxes(s, i0, j0, cap=1.0):
    """公称点を含む格子整列の部分箱 (a0,a1,b0,b1) のうち sup<=cap の、包含に関する極大元。"""
    s = np.asarray(s, float)
    nA, nB = s.shape
    ok = []
    for a0 in range(i0 + 1):
        for a1 in range(i0, nA):
            for b0 in range(j0 + 1):
                for b1 in range(j0, nB):
                    sub = s[a0:a1 + 1, b0:b1 + 1]
                    if np.isfinite(sub).all() and sub.max() <= cap:
                        ok.append((a0, a1, b0, b1))
    okset = set(ok)
    out = []
    for (a0, a1, b0, b1) in ok:
        grow = [(a0 - 1, a1, b0, b1), (a0, a1 + 1, b0, b1), (a0, a1, b0 - 1, b1), (a0, a1, b0, b1 + 1)]
        if not any(g in okset for g in grow):
            out.append((a0, a1, b0, b1))
    return out


# ---------------------------------------------------------------- 連合関数
def subsets(items):
    items = list(items)
    for r in range(len(items) + 1):
        for c in itertools.combinations(items, r):
            yield frozenset(c)


def mobius(v, players):
    """Möbius 項 m(C) = sum_{C' subset C} (-1)^{|C|-|C'|} v(C')。v: dict frozenset->float。"""
    m = {}
    for C in subsets(players):
        tot = 0.0
        for Cp in subsets(C):
            tot += (-1) ** (len(C) - len(Cp)) * v[Cp]
        m[C] = tot
    return m


def shapley(v, players):
    """特性関数 v（v(空)=0）の Shapley 値。負値もそのまま返す。"""
    players = list(players)
    n = len(players)
    phi = {}
    for j in players:
        rest = [p for p in players if p != j]
        tot = 0.0
        for C in subsets(rest):
            w = math.factorial(len(C)) * math.factorial(n - len(C) - 1) / math.factorial(n)
            tot += w * (v[C | {j}] - v[C])
        phi[j] = tot
    return phi


def coalition_summary(v, players, cap=1e6):
    """全体値、遺伝的直交性、合成ギャップ、Möbius 次数別の大きさ、Shapley。inf は cap に置換して計算。"""
    vf = {C: (min(x, cap) if np.isfinite(x) else cap) for C, x in v.items()}
    full = frozenset(players)
    pair_max = max([vf[frozenset([j])] for j in players], default=0.0)
    her = max(vf.values())
    mob = mobius(vf, players)
    by_order = {}
    for C, x in mob.items():
        by_order[len(C)] = by_order.get(len(C), 0.0) + abs(x)
    return dict(full=v[full], her=max(v.values()), pair_max=pair_max, gap=vf[full] - pair_max,
                pair_sum=sum(vf[frozenset([j])] for j in players),
                mobius_abs_by_order=by_order, shapley=shapley(vf, players))


def wilson(k, n, z=1.959963984540054):
    """割合の Wilson 信頼区間。"""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


def participation_ratio(Z):
    """有効階層数（軌道の共分散固有値の参加比）。Z: (nt, nk)。"""
    Z = np.asarray(Z, float)
    Z = Z - Z.mean(axis=0)
    ev = np.linalg.svd(Z, compute_uv=False) ** 2
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if ev.sum() > 0 else 0.0


def w1_discrete(x, p, y, q):
    """離散分布 (x,p), (y,q) の 1 次 Wasserstein 距離（CDF 差の積分）。"""
    xs = np.concatenate([x, y])
    order = np.argsort(xs, kind="stable")
    xs = xs[order]
    dp = np.concatenate([p, -np.asarray(q)])[order]
    cdf = np.cumsum(dp)[:-1]
    return float(np.abs(cdf) @ np.diff(xs))
