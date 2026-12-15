"""Tier 1（host-aware）と Tier 3（SBML）の検証。

(1) 拡張なしの細胞 1 体の定常状態が、BioModels MODEL1502270000 を libRoadRunner で解いた値と一致する
(2) 鏡像ツインの転置対称
(3) 結合定常での共有窒素の収支
(4) 炭素律速の領域では、相手の存在が受け手の生理をビット単位で変えない（領域的ゼロ）
(5) Tier 3：成長細胞の S* が前報の回帰目標 38.5 に一致し、単独の初期状態が定常である
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dprod.models import hostaware as ha
from dprod.protocols import PHYS, Runner

RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)
STATE = ["si", "a", "r", "et", "em", "q", "p", "mt", "mm", "mq", "mr", "mp", "ct", "cm", "cq", "cr", "cp"]
SBML_NAME = dict(ct="rmt", cm="rmm", cq="rmq", cr="rmr", cp="rmp")


@pytest.fixture(scope="module")
def sbml_cell():
    sbml = pytest.importorskip("dprod.models.sbml")
    return sbml.Scenario("cell")


def test_single_cell_matches_sbml(sbml_cell):
    m = ha.single()
    R = Runner(m, rtol=1e-10, atol=1e-13, max_chunks=20)
    y = R.alone_ss(0, 0.0)
    assert R.alone_ok(0, 0.0)
    assert abs(y[0] - sbml_cell.S_star) < 1e-8 * sbml_cell.S_star          # 残存基質
    c = y[m._b(0) + 2:m._b(0) + ha.NC]
    for k, nm in enumerate(STATE):
        ref = sbml_cell.x_star[SBML_NAME.get(nm, nm)]
        assert abs(c[k] - ref) <= 1e-8 * max(abs(ref), 1e-12), nm
    lam = ha.observe_traj(y[None, :], np.array([0.0]), 0, m.par)[0, 0]
    assert abs(lam - m.par.k) < 1e-9 * m.par.k                              # 定常では成長率 = 希釈率


def test_twin_transposition_symmetry_tier1():
    R = Runner(ha.twin(Nin=480.0), **RK)
    a = R.run_II(0, (1,), np.array([0.5, 0.1]))
    b = R.run_II(1, (0,), np.array([0.1, 0.5]))
    for lev in a["levels"]:
        d1, d2 = a["levels"][lev]["d"], b["levels"][lev]["d"]
        assert abs(d1 - d2) <= 1e-6 * max(1.0, abs(d1)), lev


@pytest.mark.parametrize("Nin,u", [(600.0, (0.2, 0.4)), (480.0, (0.2, 0.2))])
def test_nitrogen_balance_at_coupled_steady_state(Nin, u):
    m = ha.twin(Nin=Nin)
    R = Runner(m, **RK)
    u = np.array(u)
    y, ok = R.coupled_eq((0, 1), u)
    assert ok
    p = m.par
    dem = 0.0
    for i in (0, 1):
        o = ha.observe_traj(y[None, :], u, i, p)[0]
        dem += p.nn * (o[2] + p.sigN[i] * o[4]) * m.density(y, i)
    sup = p.k * (p.Nin - y[m.n])
    assert abs(dem - sup) < 1e-5 * sup


def test_regional_zero_is_exact_when_carbon_limited():
    R = Runner(ha.twin(Nin=600.0), **RK)
    r = R.run_II(0, (1,), np.array([0.3, 0.5]))
    assert max(r["levels"][l]["d"] for l in PHYS) < 1e-8      # 生理は動かない
    assert r["levels"]["env"]["d"] > 1.0                        # 共有窒素は動く


def test_tier3_growing_cell_calibration(sbml_cell):
    sc = sbml_cell
    assert abs(sc.S_star - 38.5) < 0.1                           # 前報の回帰目標
    init = dict(S=sc.S_star, b=1.0, X=1.0, nA=0.0, x=sc.x_star)
    out, fail = sc.run(init, u=1.0, eps=0.0, T=3000.0, n=31)
    assert fail is None
    assert abs(out["c_mu"][-1] - sc.rr["c_k"]) < 1e-7 * sc.rr["c_k"]
    assert abs(out["c_b"][-1] - 1.0) < 1e-6
    assert abs(out[sc.S][-1] - sc.S_star) < 1e-6 * sc.S_star


def test_twin_alone_switching_threshold_and_ceiling_monotonicity():
    """As heterologous load u increases, alone energy saturation s_a*(u) and the Liebig
    switching threshold N_switch(u) strictly increase, while the 10% relative-tolerance
    ceiling 10*(1/s_a*(u) - 1) strictly decreases."""
    m = ha.twin(Nin=480.0, liebig=True)
    R = Runner(m, **RK)
    us = [0.0, 0.2, 0.4, 0.6]
    n_sw, ceil = [], []
    for u in us:
        y = R.alone_ss(0, u)
        o = ha.observe_traj(y[None, :], np.array([u, 0.0]), 0, m.par)[0]
        sa = 1.0 - o[8]
        n_sw.append(m.par.KN * sa / (1.0 - sa))
        ceil.append(10.0 * (1.0 / sa - 1.0))
    assert all(n_sw[i] < n_sw[i + 1] for i in range(len(us) - 1))
    assert all(ceil[i] > ceil[i + 1] for i in range(len(us) - 1))


def test_twin_temporal_convergence_dt025_vs_dt005():
    """At Nin=480, Liebig, protocol I, joint (0.6, 0.6), dt=0.25 min agrees with dt=0.05 min
    within 1% on growth rate and energy saturation."""
    m = ha.twin(Nin=480.0, liebig=True)
    R = Runner(m, nt=601, **RK)
    t_fine = np.linspace(0.0, 6000.0, 24001)
    t_ref = np.linspace(0.0, 6000.0, 120001)
    r_f = R.run_I((0, 1), np.array([0.6, 0.6]), np.array([0.2, 0.2]), receivers=(0,), t=t_fine)[0]
    r_r = R.run_I((0, 1), np.array([0.6, 0.6]), np.array([0.2, 0.2]), receivers=(0,), t=t_ref)[0]
    for lev in ("cell", "met", "pop"):
        df, dr = r_f["levels"][lev]["d"], r_r["levels"][lev]["d"]
        assert abs(df - dr) <= 0.01 * dr, (lev, df, dr)
    assert r_f["levels"]["cell"]["d"] > 1.0


def test_catalytic_sink_steady_state_equivalence():
    """Catalytic enzyme-proportional nitrogen sink (catN=True) matches translation-coupled
    nitrogen demand (catN=False) at steady state to machine precision."""
    m_jp = ha.twin(Nin=1000.0, liebig=True, sigN=3.0, catN=False)
    m_p = ha.twin(Nin=1000.0, liebig=True, sigN=3.0, catN=True)
    R_jp = Runner(m_jp, nt=601, **RK)
    R_p = Runner(m_p, nt=601, **RK)
    for u in (0.0, 0.2, 0.6):
        y1 = R_jp.alone_ss(0, u)
        y2 = R_p.alone_ss(0, u)
        b = m_jp.npool
        o1 = np.empty(9); o2 = np.empty(9)
        ha._cell(y1[b + 2:b + ha.NC], y1[0], 1.0, 1.0, 0.0, 0.0, 0.0, m_jp.par, 0, u * 100.0, o1)
        ha._cell(y2[b + 2:b + ha.NC], y2[0], 1.0, 1.0, 0.0, 0.0, 0.0, m_p.par, 0, u * 100.0, o2)
        d_jp = float(m_jp.par.nn * (o1[2] + 3.0 * o1[4]) * y1[b])
        d_p = float(m_p.par.nn * (o2[2] + 3.0 * ha.nx * m_p.par.k * y2[b + 2 + 6]) * y2[b])
        assert abs(d_jp - d_p) <= 1e-10 * max(d_jp, 1.0)


def test_logit_energy_saturation_identity():
    """For energy saturation s_a = a/(K_gamma + a), logit(s_a) equals ln(a/K_gamma) identically,
    removing the [0,1] relative-tolerance upper ceiling."""
    for a in (0.5, 1.0, 10.0, 500.0):
        sa = a / (ha.Kgamma + a)
        logit_sa = np.log(sa / (1.0 - sa))
        assert abs(logit_sa - np.log(a / ha.Kgamma)) < 1e-12


def test_stringent_downregulation_bounds_energy_without_dissipation():
    """With nitrogen-dependent stringent throttling (strK=2, str_r=True) and zero artificial
    dissipation (spill0=0), energy saturation stays bounded well below 1 while preserving
    joint-only growth-rate failure at Nin=480 (protocol I)."""
    m0 = ha.twin(Nin=480.0, liebig=True, strK=0.0)
    m_def = ha.twin(Nin=480.0, liebig=True)
    R0 = Runner(m0, nt=601, **RK); Rd = Runner(m_def, nt=601, **RK)
    assert np.max(np.abs(R0.alone_ss(0, 0.2) - Rd.alone_ss(0, 0.2))) == 0.0

    ms_ = ha.twin(Nin=480.0, liebig=True, strK=2.0, str_r=True, spill0=0.0)
    Rs = Runner(ms_, nt=601, **RK)
    r_a = Rs.run_I((0, 1), np.array([0.2, 0.6]), np.array([0.2, 0.2]), receivers=(0,))[0]
    r_b = Rs.run_I((0, 1), np.array([0.6, 0.2]), np.array([0.2, 0.2]), receivers=(0,))[0]
    res_j = Rs.run_I((0, 1), np.array([0.6, 0.6]), np.array([0.2, 0.2]), receivers=(0,), keep=True)
    oc = ms_.observe(res_j["traj"][:, 0], np.array([0.6, 0.6]), np.ones(2, np.int64), 0)
    assert float(np.max(oc["met"][1][:, 0])) < 0.25
    assert r_a["levels"]["cell"]["d"] < 1.0 and r_b["levels"]["cell"]["d"] < 1.0
    assert res_j[0]["levels"]["cell"]["d"] > 1.0


def test_catalytic_plus_stringent_invasion_joint_only():
    """Combining a catalytic enzyme-coupled nitrogen sink (catN=True) with stringent
    throttling (strK=2, str_r=True) and zero artificial dissipation (spill0=0) yields
    bounded energy and clean joint-only growth-rate failure under protocol II invasion."""
    m = ha.twin(Nin=480.0, liebig=True, catN=True, strK=2.0, str_r=True, spill0=0.0)
    R = Runner(m, nt=601, **RK)
    r_a = R.run_II(0, (1,), np.array([0.2, 0.6]))
    r_b = R.run_II(0, (1,), np.array([0.6, 0.2]))
    r_j = R.run_II(0, (1,), np.array([0.6, 0.6]), keep=True)
    oc = m.observe(r_j["traj"][:, 0], np.array([0.6, 0.6]), np.ones(2, np.int64), 0)
    assert float(np.max(oc["met"][1][:, 0])) < 0.25
    assert r_a["levels"]["cell"]["d"] < 0.6 and r_b["levels"]["cell"]["d"] < 0.6
    assert r_j["levels"]["cell"]["d"] > 1.8
