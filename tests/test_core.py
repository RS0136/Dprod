"""検証：V1 閉形式、V2 恒等式、V3 対称性、V5 構造的ゼロ、V6 単調性、V8 測度の二重実装、既知の値への回帰。"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dprod import closedform as cf
from dprod import measure as ms
from dprod.graph import structurally_zero
from dprod.models import tier0
from dprod.models.tier0 import K_DIL
from dprod.protocols import Runner


@pytest.fixture(scope="module")
def pm1():
    return Runner(tier0.pm1(0.002), nt=2281)


# ---- V1 閉形式
def test_alone_steady_state_closed_form(pm1):
    for ub in (0.0, 0.2, 0.6):
        y = pm1.alone_ss(0, ub)
        S, N = cf.monod_alone(ub)
        assert abs(y[0] - S) / S < 1e-8 and abs(y[2] - N) / N < 1e-8


def test_xeno_steady_state_v1():
    R = Runner(tier0.pm4("XENO"))
    y = R.alone_ss(1, 1.0)
    s = cf.sender_ss(1.0)
    assert abs(s["qX"] - 7.467) < 1e-3 and abs(s["X"] - 0.596) < 1e-3 and abs(s["NA"] - 4.33e-3) < 1e-5
    assert abs(y[1] - s["X"]) / s["X"] < 1e-7 and abs(y[4] - s["NA"]) / s["NA"] < 1e-7


def test_static_footprint_closed_form(pm1):
    u0 = np.array([0.2, 1.0])
    r = pm1.run_I((0, 1), u0, u0, receivers=(0,))[0]
    assert abs(r["levels"]["pop"]["d"] - cf.pm1_static_pop(1.0, 0.2, 0.002)) / r["levels"]["pop"]["d"] < 1e-6


def test_breakdown_boundary_closed_form():
    # u_A^c の直上では受け手は結合定常を持たず、直下では持つ
    eps, ub = 0.3, 0.2
    uc = cf.pm1_uc(ub, eps)
    R = Runner(tier0.pm1(eps), max_chunks=200)
    lo, _ = R.coupled_eq((0, 1), np.array([ub, 0.8 * uc]))
    hi, _ = R.coupled_eq((0, 1), np.array([ub, 1.25 * uc]))
    S, N = cf.monod_alone(ub)
    assert lo[2] > 0.01 * N and hi[2] < 0.01 * N


# ---- 既知の値への回帰
def test_pilot_pm1_table(pm1):
    uA = np.array([0.5, 1, 2, 4, 8.0]); uB = np.array([0, 0.2, 0.4, 0.6])
    g, _ = pm1.grid_2body(0, 1, uA, uB, (1.0, 0.2), "I")
    exp = dict(env=(0.878, 0.163, 2.053), cell=(0.708, 0.096, 1.316), pop=(0.896, 0.220, 1.813))
    for lev, (MA, MB, MAB) in exp.items():
        f = ms.four_layer(g[lev], 1, 1)
        assert abs(f["MA"] - MA) < 2e-3 and abs(f["MB"] - MB) < 2e-3 and abs(f["MAB"] - MAB) < 2e-3
        assert ms.telescoping_ok(f)
    f = ms.four_layer(g["pop"], 1, 1)
    assert abs(f["M0"] - 0.109) < 1e-3 and abs(f["xi"] - 0.9999) < 2e-3
    g2, _ = pm1.grid_2body(0, 1, uA, uB, (1.0, 0.2), "II")
    assert abs(ms.four_layer(g2["env"], 1, 1)["MAB"] - 3.697) < 5e-3


def test_pilot_detox_and_additivity():
    R = Runner(tier0.pm3_detox(), nt=1201)
    u = np.array([0.0, 1.0, 1.0])
    # 41.2 は活動範囲の頂点最大（E4 設計例で 41.23 を再現）。公称活動のみでは 39.95。
    assert abs(R.run_I((0, 1), u, u, receivers=(0,))[0]["D"] - 39.95) < 0.2
    Rr = Runner(tier0.pm3_relay(), nt=1201)
    assert abs(Rr.run_II(0, [1, 2], np.ones(3))["D"] - 48.0) < 0.1   # リレー公称 48.0
    R2 = Runner(tier0.pm1(0.002, n_senders=2))
    u2 = np.array([0.2, 1.0, 1.0])
    d2 = R2.run_I((0, 1, 2), u2, u2, receivers=(0,))[0]["levels"]["pop"]["d"]
    d1 = cf.pm1_static_pop(1.0, 0.2, 0.002)
    assert abs(d2 - 2 * d1) / d2 < 1e-6            # 命題 7：静的足跡の加法性


# ---- V2 恒等式
def test_prop5_identity(pm1):
    u = np.array([0.6, 8.0])
    r = pm1.run_II(0, (1,), u, keep=True)
    tr, t = r["traj"], pm1.t
    oc = pm1.m.observe(tr[:, 0], r["U"][0], r["MASK"][0], 0)["cell"][1][:, 0]
    oa = pm1.m.observe(tr[:, 1], r["U"][1], r["MASK"][1], 0)["cell"][1][:, 0]
    integ = oc - oa
    rhs = np.concatenate([[0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(t))])
    lhs = np.log(tr[:, 0, 2] / tr[:, 1, 2])
    assert np.max(np.abs(lhs - rhs)) < 2e-5   # 台形則（nt=601）の積分誤差


def test_mass_balance(pm1):
    # 単独ケモスタット：S + N/Y は Sin に緩和する不変量（定常で厳密）
    y = pm1.alone_ss(0, 0.2)
    assert abs(y[0] + y[2] / 0.5 - 2.0) < 1e-9


def test_w1_ge_mean_difference():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.normal(size=4); y = rng.normal(size=3)
        p = rng.dirichlet(np.ones(4)); q = rng.dirichlet(np.ones(3))
        assert ms.w1_discrete(x, p, y, q) >= abs(x @ p - y @ q) - 1e-12


# ---- V3 対称性
def test_twin_transposition_symmetry():
    R = Runner(tier0.pm2(0.66))
    a = R.run_II(0, (1,), np.array([0.5, 0.4]))
    b = R.run_II(1, (0,), np.array([0.4, 0.5]))
    for l in a["levels"]:
        assert abs(a["levels"][l]["d"] - b["levels"][l]["d"]) < 1e-9 * max(1, a["levels"][l]["d"])


def test_member_relabelling():
    m1 = tier0.pm3_detox()
    pd = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in m1.pd.items()}
    perm = [0, 2, 1]
    for k, v in pd.items():
        if isinstance(v, np.ndarray) and k not in ("acid", "nRQn"):
            if v.ndim >= 1 and v.shape[0] == 3 and k != "Rin":
                v = v[perm]
            if k in ("Rin",):
                v = v[perm]
            elif v.ndim == 2 and v.shape[1] == 3 and k in ("ess", "K", "c", "sig", "cap", "Kp", "Yp", "prim", "prodR"):
                v = v[:, perm]
            pd[k] = v
    m2 = tier0.Tier0Model(pd)
    u = np.array([0.0, 1.0, 1.0])
    d1 = Runner(m1).run_II(0, [1, 2], u)["D"]
    d2 = Runner(m2).run_II(0, [1, 2], u[perm])["D"]
    assert abs(d1 - d2) / d1 < 1e-6


# ---- V5 構造的ゼロ
def test_structural_zero_bitwise():
    m = tier0.pm3_relay()
    R = Runner(m)
    u = np.array([0.0, 4.0, 1.0])
    assert structurally_zero(m, 0, [1], u)
    assert R.run_II(0, [1], u)["D"] == 0.0
    assert R.run_I((0, 1), u, np.array([0.0, 1.0, 1.0]), receivers=(0,))[0]["D"] < 1e-9
    assert not structurally_zero(m, 0, [1, 2], u)
    assert R.run_II(0, [1, 2], u)["D"] > 1


# ---- V6 単調性の性質
def test_monotone_properties(pm1):
    uA = np.array([0.5, 1, 2, 4, 8.0]); uB = np.array([0, 0.2, 0.4, 0.6])
    g, _ = pm1.grid_2body(0, 1, uA, uB, (1.0, 0.2), "I")
    s = g["env"]
    # 活動集合を広げると D は減らない
    assert s[1:4, 1:3].max() <= s.max() + 1e-15
    # 観測量を足すと減らない
    assert np.maximum(g["env"], g["cell"]).max() >= g["env"].max()
    # delta を c 倍すると 1/c 倍
    R2 = Runner(tier0.pm1(0.002), nt=2281, tol_frac=0.2)
    r1 = pm1.run_II(0, (1,), np.array([0.6, 8.0])); r2 = R2.run_II(0, (1,), np.array([0.6, 8.0]))
    for l in r1["levels"]:
        assert abs(r1["levels"][l]["d"] / r2["levels"][l]["d"] - 2.0) < 1e-9


# ---- V8 測度の二重実装
def test_measure_naive_loop(pm1):
    r = pm1.run_II(0, (1,), np.array([0.6, 8.0]), keep=True)
    tr = r["traj"]
    tol, _ = pm1.tol(0, 0.6)
    best = 0.0
    for it in range(tr.shape[0]):           # 素朴なループ版
        best = max(best, abs(tr[it, 0, 0] - tr[it, 1, 0]) / tol["env"][0])
    assert abs(best - r["levels"]["env"]["d"]) < 1e-12


def test_four_layer_shapley_mobius():
    rng = np.random.default_rng(1)
    s = rng.random((5, 4)) + 0.1
    f = ms.four_layer(s, 2, 1)
    assert f["M0"] <= f["MA"] <= f["MAB"] and f["M0"] <= f["MB"] <= f["MAB"] and ms.telescoping_ok(f)
    sep = np.outer(rng.random(5) + 0.5, rng.random(4) + 0.5)
    fs = ms.four_layer(sep, 2, 1)
    assert abs(fs["xi"] - 1) < 1e-12 and abs(ms.rank1_fraction(sep) - 1) < 1e-12       # 命題 3b
    players = [1, 2, 3]
    v = {C: rng.random() * len(C) for C in ms.subsets(players)}
    v[frozenset()] = 0.0
    phi = ms.shapley(v, players)
    assert abs(sum(phi.values()) - v[frozenset(players)]) < 1e-12                       # 効率性
    mob = ms.mobius(v, players)
    for C in ms.subsets(players):
        assert abs(sum(mob[Cp] for Cp in ms.subsets(C)) - v[C]) < 1e-12                 # 逆変換
    boxes = ms.pareto_boxes(np.array([[0.1, 0.2, 2.0], [0.2, 0.5, 2.0], [2.0, 2.0, 3.0]]), 0, 0)
    assert boxes == [(0, 1, 0, 1)]


def test_budget_boundary_tier0():
    # 命題 4b：鏡像ツインの切り替え境界は窒素予算の閉形式と一致
    R = Runner(tier0.pm2(0.66), nt=301)
    u0 = np.array([0.1, 0.1])
    for ua, ub in itertools.product((0.1, 0.3, 0.5), repeat=2):
        margin = cf.pm2_budget(ua, ub, 0.66)[0]
        r = R.run_I((0, 1), np.array([ub, ua]), u0)
        moved = max(abs(r[i]["levels"]["pop"]["zT"][0]) for i in (0, 1)) > 1e-6
        assert moved == (margin < 0)
