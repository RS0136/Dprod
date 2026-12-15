"""閉形式（V1）：定常状態、R*、静的足跡、破綻境界、積則、窒素予算。PM1 / PM2 用。"""
from __future__ import annotations

import numpy as np

from .models.tier0 import K_DIL, MU0, V1_SENDER


def monod_alone(uB, Sin=2.0, KB=0.05, YB=0.5, mu0=MU0, k=K_DIL, load=1.0):
    """負荷つき Monod 受け手の単独定常：S* = K k / (mu0(1-u) - k)、N* = Y (Sin - S*)。"""
    S = KB * k / (mu0 * (1 - load * uB) - k)
    return S, YB * (Sin - S)


def sender_ss(uA, eps=0.0, Sstar=None, KS=0.05, grow_on_leak=False, k=K_DIL, s=V1_SENDER):
    """v1 型送り手の定常：q_X, X, 密度 N_A, 共有栄養の取り込み q_S（単位バイオマスあたり）。"""
    qS = eps * uA * s["V"] * Sstar / (KS + Sstar) if eps > 0 else 0.0
    qX = (k + s["m"]) / s["Y"] - (qS if grow_on_leak else 0.0)
    X = s["KX"] * qX / (uA * s["V"] - qX)
    NA = k * (s["Xin"] - X) / qX
    return dict(qX=qX, X=X, NA=NA, qS=qS, phi=NA * qS)


def pm1_static_pop(uA, uB, eps, Sin=2.0, KB=0.05, YB=0.5, tolfrac=0.1, k=K_DIL):
    """集団階層の静的偏差（結合定常 対 単独定常）= phi / (k (Sin - S*)) / tolfrac。"""
    S, N = monod_alone(uB, Sin, KB, YB)
    phi = sender_ss(uA, eps, S, KB)["phi"]
    return phi / (k * (Sin - S)) / tolfrac


def pm1_uc(uB, eps, Sin=2.0, KB=0.05, YB=0.5, k=K_DIL):
    """破綻境界 u_A^c(u_B)：送り手が受け手の取り分をすべて取る phi(u_A) = k (Sin - S*)。二分法。"""
    S, N = monod_alone(uB, Sin, KB, YB)
    f = lambda ua: sender_ss(ua, eps, S, KB)["phi"] - k * (Sin - S)
    lo, hi = 0.4, 1e6
    if f(hi) < 0:
        return np.inf
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return hi


def pm2_budget(uA, uB, Nin, KC=0.05, KN=0.01, Cin=2.0, YC=0.5, YN=5.0, sigma=2.0, mu0=MU0, k=K_DIL):
    """鏡像ツインの窒素予算：両者が炭素律速に留まる条件 = 需要の和 <= k (Nin - N*)。

    N* は u の大きい側が窒素律速に切り替わる窒素濃度（Liebig の交点）。戻り値 (余裕, 需要, 供給, N*)。"""
    dem = 0.0
    Nstar = 0.0
    for u in (uA, uB):
        C = KC * k / (mu0 * (1 - u) - k)          # 炭素律速での残存炭素
        Ni = YC * (Cin - C)                        # 密度
        dem += k * Ni * (1 + sigma * u) / YN       # 窒素需要（流束）
        # 切り替え点：N/(KN+N) = C/(KC+C) = k/(mu0(1-u))
        th = k / (mu0 * (1 - u))
        Nstar = max(Nstar, KN * th / (1 - th))
    sup = k * (Nin - Nstar)
    return sup - dem, dem, sup, Nstar
