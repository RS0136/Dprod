"""E5（分布階層）の恒等式・不等式の検査。 PYTHONPATH=. pytest tests/test_E5.py"""
import os
import sys

import numpy as np
from scipy.stats import wasserstein_distance

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dprod.models import structured as st  # noqa: E402

P = st.pvec(st.DEFAULTS)
K = st.K_DIL
T = np.linspace(0.0, 6000.0, 301)


def test_w1_discrete_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, b = rng.uniform(0, 1, 3), rng.uniform(0, 1, 4)
        wa, wb = rng.uniform(0.01, 1, 3), rng.uniform(0.01, 1, 4)
        assert abs(st.w1_discrete(a, wa, b, wb) - wasserstein_distance(a, b, wa, wb)) < 1e-12


def test_w1_samples_matches_scipy():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=500), rng.normal(0.3, 2.0, size=500)
    assert abs(st.w1_samples(x, y) - wasserstein_distance(x, y)) < 1e-12


def test_steady_mean_growth_rate_is_dilution_rate():
    """死亡のないケモスタットの定常では、単独でも結合でも集団平均成長率 = k。分布は動く。"""
    y = st.coupled_ss(P, 2.0, 0.25)
    O = st.observe(y[None, :], P, 0.25)[0]
    assert abs(O[0] - K) / K < 1e-10 and abs(O[1] - K) / K < 1e-10
    assert abs(O[0] - O[1]) / (0.1 * K) < 1e-6
    assert O[2] / (0.1 * K) > 1.0


def test_w1_bounds_along_trajectory():
    """V2: |Δ平均| <= W1 <= |Δ平均| + 形状項。"""
    Y = st.run_protocol_II(P, (2.0, 0.4), T)
    O = st.observe(Y, P, 0.4)
    dm = np.abs(O[:, 0] - O[:, 1])
    assert np.all(O[:, 2] >= dm - 1e-15)
    assert np.all(O[:, 2] <= dm + O[:, 3] + 1e-15)


def test_structural_zero_is_bitwise():
    """aT=0 なら送り手から受け手への依存路がなく、同時積分で単独と結合がビット単位で一致。"""
    p0 = st.pvec(dict(st.DEFAULTS, aT=0.0))
    Y = st.run_protocol_II(p0, (2.0, 0.25), T)
    assert np.array_equal(Y[:, 0:4], Y[:, 7:11])


def test_population_identity_prop5():
    """命題 5: ln(N_c/N_a)(t) = ∫(平均成長率_c - 平均成長率_a) ds（死亡なし、希釈共通）。"""
    t = np.linspace(0.0, 6000.0, 6001)
    Y = st.run_protocol_II(P, (2.0, 0.25), t)
    O = st.observe(Y, P, 0.25)
    lhs = np.log(O[-1, 4] / O[-1, 5]) - np.log(O[0, 4] / O[0, 5])
    d = O[:, 0] - O[:, 1]
    rhs = np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(t))
    assert abs(lhs - rhs) < 1e-6


def test_abm_common_random_numbers_exact_zero():
    """同じ乱数で、依存路のない結合実行（aT=0）は単独実行と完全に一致する。"""
    p0 = st.pvec(dict(st.DEFAULTS, aT=0.0))
    a = st.abm_run(p0, 2.0, 0.2, True, 3, 500, 100.0, 300.0, 1.0, 30, 0.1, 600.0)
    b = st.abm_run(p0, 2.0, 0.2, False, 3, 500, 100.0, 300.0, 1.0, 30, 0.1, 600.0)
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    c = st.abm_run(P, 2.0, 0.2, True, 3, 500, 100.0, 300.0, 1.0, 30, 0.1, 600.0)
    assert np.array_equal(c[1][0], b[1][0]) and not np.array_equal(c[1][-1], b[1][-1])


def test_bistable_has_two_alone_states():
    pb = st.pvec(st.BISTABLE)
    lo = st.alone_ss(pb, 0.2)
    hi = st.alone_ss(pb, 0.2, start=np.array([0.1, 0.2, 0.8, 0.8]))
    assert lo[2] / (lo[1] + lo[2]) < 0.1 < 0.5 < hi[2] / (hi[1] + hi[2])
