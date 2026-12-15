"""実験 E5: 分布階層（仮説 H5）。

    PYTHONPATH=. .venv/bin/python experiments/E5_distribution.py          # 実行と図
    PYTHONPATH=. .venv/bin/python experiments/E5_distribution.py --fig    # 図だけ（結果ファイルから）

出力: results/E5/summary.json, results/E5/report.md, figures/fig7_distribution.png
"""
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dprod.models import structured as st  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'results', 'E5')
FIG = os.path.join(ROOT, 'figures', 'fig7_distribution.png')
NJ = 20
K = st.K_DIL
TRES = 600.0
TOL_MU = 0.1 * K            # 単独の平均成長率（定常で k）の 10%

# 契約の既定値（E5 用）
UA = np.linspace(0.0, 2.0, 9)       # 送り手: 誘導物質の分泌、公称 0.5
UB = np.linspace(0.0, 0.5, 9)       # 受け手: 負荷、公称 0.25
IA0, IB0 = 2, 4
T_EVAL = np.linspace(0.0, 6000.0, 601)


def four_layer(M):
    """M[iA, iB] のスコア行列から 4 層量。"""
    m0 = float(M[IA0, IB0]); mA = float(M[:, IB0].max()); mB = float(M[IA0, :].max()); mAB = float(M.max())
    xi = mAB * m0 / (mA * mB) if mA * mB > 0 else None
    return dict(M0=m0, M_A=mA, M_B=mB, M_AB=mAB, D_A=mA - m0, D_B=mB - m0, D_x=mAB - max(mA, mB), xi=xi)


# ================================================================ (a) 構造化 ODE
def _static_point(p, uA, uB):
    y = st.coupled_ss(p, uA, uB)
    O = st.observe(y[None, :], p, uB)[0]
    res = float(np.abs(st.rhs(0.0, y, p, uA, uB)).max())
    return [abs(O[0] - O[1]) / TOL_MU, O[2] / TOL_MU, O[3] / TOL_MU, abs(O[4] - O[5]) / (0.1 * O[5]),
            abs(O[6] - O[7]) / (0.1 * O[7]), O[9], O[10], res, abs(O[0] - K) / K]


def _dyn_point(p, proto, uA, uB, yeq):
    if proto == 'I':
        Y = st.run_protocol_I(p, (UA[IA0], UB[IB0]), (uA, uB), T_EVAL, yeq=yeq)
    else:
        Y = st.run_protocol_II(p, (uA, uB), T_EVAL)
    O = st.observe(Y, p, uB)
    ya = st.alone_ss(p, uB)
    s = st.scores(O, TOL_MU, 0.1 * (ya[1] + ya[2]), 0.1 * ya[0])
    v2 = float((O[:, 2] - np.abs(O[:, 0] - O[:, 1])).min() / TOL_MU)          # W1 - |Δ平均| >= 0
    tri = float((np.abs(O[:, 0] - O[:, 1]) + O[:, 3] - O[:, 2]).min() / TOL_MU)  # 平均項 + 形状項 >= W1
    return ({k: float(v.max()) for k, v in s.items()}, {k: float(v[-1]) for k, v in s.items()}, v2, tri)


def _random_static(seed):
    rng = np.random.default_rng(seed)
    d = dict(st.DEFAULTS)
    for key in ['phi', 'a0', 'b', 'aT']:
        d[key] = d[key] * 4.0 ** rng.uniform(-1, 1)
    d['phi'] = min(d['phi'], 0.8)
    uB = rng.uniform(0.0, 0.5); uA = 2.0
    p = st.pvec(d)
    r = _static_point(p, uA, uB)
    return dict(phi=d['phi'], a0=d['a0'], b=d['b'], aT=d['aT'], uB=uB, mean=r[0], w1=r[1], shape=r[2], res=r[7])


def _last_above(t, x, thr):
    """x > thr である最後の時刻（なければ None）。"""
    i = np.where(x > thr)[0]
    return None if i.size == 0 else float(t[i[-1]])


def _memory_case(model, kind, par):
    """履歴: パルス（結合平衡から u_A を上げて戻す）または定着できない侵入者（プロトコル II）。"""
    d = st.BISTABLE if model == 'bistable' else st.DEFAULTS
    p = st.pvec(d); uB = 0.2
    t = np.linspace(0.0, 40 * TRES, 2401)
    tol_tx = st.calibrate_tx(p, uB, TOL_MU)
    if kind == 'pulse':
        u_hi, dur = par
        Y = st.run_pulse(p, uB, 0.0, u_hi, dur * TRES, t)
        t_off = dur * TRES
    else:
        uA, alpha = par
        Y = st.run_protocol_II(p, (uA, uB), t, alpha=alpha, sender_fed=False)
        t_off = 0.0
    O = st.observe(Y, p, uB)
    ya = st.alone_ss(p, uB)
    s = st.scores(O, TOL_MU, 0.1 * (ya[1] + ya[2]), 0.1 * ya[0])
    tx = O[:, 8] / tol_tx
    env_all = np.maximum(tx, s['envS'])
    t_tx = _last_above(t, tx, 1.0)
    t_env = _last_above(t, env_all, 1.0)
    t_w = _last_above(t, s['w1'], 1.0)
    cens = bool(s['w1'][-1] > 1.0)

    def mem(t_ref):
        if t_w is None:
            return 0.0
        if t_ref is None:
            t_ref = t_off
        return max(0.0, (t_w - t_ref) / TRES)
    out = dict(model=model, kind=kind, par=list(par), tol_tx=tol_tx, peak_tx=float(tx.max()),
               peak_w1=float(s['w1'].max()), peak_mean=float(s['mean'].max()),
               t_tx_return=None if t_tx is None else t_tx / TRES,
               t_env_return=None if t_env is None else t_env / TRES,
               env_returns=bool(env_all[-1] <= 1.0),
               t_w1_last=None if t_w is None else t_w / TRES, censored=cens,
               memory_after_tx=mem(t_tx), memory_after_env=(mem(t_env) if env_all[-1] <= 1.0 else None),
               D_irr_w1=float(s['w1'][-1]), D_irr_mean=float(s['mean'][-1]), D_irr_envS=float(s['envS'][-1]),
               fs_end=float(O[-1, 9]), fs_alone=float(O[-1, 10]))
    out['series'] = dict(t=(t[::8] / TRES).tolist(), tx=tx[::8].tolist(), envS=s['envS'][::8].tolist(),
                         w1=s['w1'][::8].tolist(), mean=s['mean'][::8].tolist(), shape=s['shape'][::8].tolist())
    return out


def run_ode():
    p = st.pvec(st.DEFAULTS)
    res = dict(grid=dict(uA=UA.tolist(), uB=UB.tolist(), nominal=[float(UA[IA0]), float(UB[IB0])]))
    nrun = 0
    # --- 1. 定常マップ（H5a）
    r = Parallel(n_jobs=NJ)(delayed(_static_point)(p, a, b) for a in UA for b in UB)
    r = np.array(r).reshape(9, 9, -1); nrun += 81
    names = ['mean', 'w1', 'shape', 'pop', 'envS', 'fs_c', 'fs_a', 'residual', 'mean_minus_k_rel']
    res['static'] = {n: r[:, :, i].tolist() for i, n in enumerate(names)}
    res['static']['four_layer'] = {n: four_layer(r[:, :, i]) for i, n in enumerate(names[:5])}
    res['H5a'] = dict(max_mean_static=float(r[:, :, 0].max()), max_w1_static=float(r[:, :, 1].max()),
                      frac_grid_w1_gt1=float((r[:, :, 1] > 1).mean()),
                      max_residual=float(r[:, :, 7].max()), max_mean_minus_k_rel=float(r[:, :, 8].max()),
                      uA_first_w1_gt1=float(UA[np.argmax(r[:, IB0, 1] > 1)]) if (r[:, IB0, 1] > 1).any() else None,
                      tol_tx_calibrated=st.calibrate_tx(p, float(UB[IB0]), TOL_MU))
    res['H5a']['pass'] = bool(res['H5a']['max_mean_static'] <= 1e-6 and res['H5a']['max_w1_static'] > 1.0)
    # --- 2. プロトコル I / II の動的マップ
    yeq = st.coupled_ss(p, UA[IA0], UB[IB0])
    res['dynamic'] = {}
    v2min = np.inf; trimin = np.inf
    for proto in ['I', 'II']:
        r = Parallel(n_jobs=NJ)(delayed(_dyn_point)(p, proto, a, b, yeq) for a in UA for b in UB)
        nrun += 81
        ent = {}
        for key in ['mean', 'w1', 'shape', 'pop', 'envS']:
            M = np.array([x[0][key] for x in r]).reshape(9, 9)
            Tm = np.array([x[1][key] for x in r]).reshape(9, 9)
            ent[key] = dict(sup=M.tolist(), terminal=Tm.tolist(), four_layer=four_layer(M))
        v2min = min(v2min, min(x[2] for x in r)); trimin = min(trimin, min(x[3] for x in r))
        res['dynamic'][proto] = ent
    res['V2'] = dict(min_w1_minus_absmean=v2min, min_mean_plus_shape_minus_w1=trimin,
                     ok=bool(v2min >= -1e-9 and trimin >= -1e-9))
    # --- 3. 構造的ゼロ（aT=0: 送り手から受け手への依存路なし）: ビット単位で 0
    d0 = dict(st.DEFAULTS, aT=0.0); p0 = st.pvec(d0)
    Y = st.run_protocol_II(p0, (2.0, 0.25), T_EVAL); nrun += 1
    res['structural_zero'] = dict(max_abs_diff=float(np.abs(Y[:, 0:4] - Y[:, 7:11]).max()),
                                  bitwise=bool(np.array_equal(Y[:, 0:4], Y[:, 7:11])))
    # --- 4. 仮定値の無作為抽出（定常、u_A=2）
    rr = Parallel(n_jobs=NJ)(delayed(_random_static)(s) for s in range(300)); nrun += 300
    w = np.array([x['w1'] for x in rr]); m = np.array([x['mean'] for x in rr]); sh = np.array([x['shape'] for x in rr])
    res['random_static'] = dict(n=300, max_mean=float(m.max()), frac_w1_gt1=float((w > 1).mean()),
                                w1_quantiles=np.quantile(w, [0.05, 0.5, 0.95]).tolist(),
                                max_abs_w1_minus_shape=float(np.abs(w - sh).max()),
                                max_residual=float(max(x['res'] for x in rr)))
    # --- 5. 履歴（H5b）
    cases = []
    for model in ['monostable', 'bistable']:
        for u_hi in [1.0, 2.0, 4.0]:
            for dur in [0.5, 1.0, 2.0, 4.0]:
                cases.append((model, 'pulse', (u_hi, dur)))
        for uA in [1.0, 2.0, 4.0]:
            for alpha in [1.0, 10.0, 100.0]:
                cases.append((model, 'failed_invasion', (uA, alpha)))
    mm = Parallel(n_jobs=NJ)(delayed(_memory_case)(*c) for c in cases); nrun += len(cases)
    keep = {('monostable', 'pulse', (4.0, 2.0)), ('bistable', 'pulse', (2.0, 2.0)),
            ('bistable', 'pulse', (1.0, 0.5)), ('bistable', 'failed_invasion', (2.0, 10.0))}
    for c, x in zip(cases, mm):
        if c not in keep:
            x.pop('series')
    res['memory'] = mm

    def summ(model):
        xs = [x for x in mm if x['model'] == model and x['peak_w1'] > 1.0]
        ma = [x['memory_after_tx'] for x in xs]
        me = [x['memory_after_env'] for x in xs if x['memory_after_env'] is not None]
        return dict(n_cases=len([x for x in mm if x['model'] == model]), n_w1_exceeds=len(xs),
                    n_memory_tx_ge1=int(sum(v >= 1.0 for v in ma)), memory_tx_range=[min(ma), max(ma)] if ma else None,
                    n_censored=int(sum(x['censored'] for x in xs)),
                    n_env_all_returns=len(me), n_memory_env_ge1=int(sum(v >= 1.0 for v in me)),
                    memory_env_range=[min(me), max(me)] if me else None,
                    D_irr_w1_max=max(x['D_irr_w1'] for x in xs) if xs else 0.0)
    res['H5b'] = dict(monostable=summ('monostable'), bistable=summ('bistable'),
                      note='memory_after_tx: 送り手由来の曝露 Tx が曝露較正許容幅に戻ってから W1/δ>1 が続く滞留時間数。'
                           'memory_after_env: 残存基質 S も含めた全環境変数が許容内に戻ってから。censored は 40 滞留時間の末尾でも W1>1。')
    b = res['H5b']['bistable']; mo = res['H5b']['monostable']
    res['H5b']['pass_sender_exposure'] = bool(b['n_memory_tx_ge1'] > 0)
    res['H5b']['pass_all_env'] = bool((b['n_memory_env_ge1'] + mo['n_memory_env_ge1']) > 0)
    res['n_runs'] = nrun
    return res


# ================================================================ (b) エージェントベース
ABM = dict(n=10000, t_burn=3000.0, t_end=6000.0, dt=1.0, rec_every=60, rp=0.1, P0=600.0, uB=0.2)


def _abm(p, uA, coupled, seed, n):
    return st.abm_run(p, uA, ABM['uB'], coupled, seed, n, ABM['t_burn'], ABM['t_end'], ABM['dt'],
                      ABM['rec_every'], ABM['rp'], ABM['P0'])


def _pair(tag, aT, uA, coupledA, seedA, seedB, n, save=False):
    """A（結合または単独）対 B（単独）。成長率と蛋白質の W1 の時系列と平均の差を返す。"""
    p = st.pvec(dict(st.DEFAULTS, aT=aT))
    tr, G1, P1, E1 = _abm(p, uA, coupledA, seedA, n)
    _, G2, P2, E2 = _abm(p, uA, False, seedB, n)
    tol_p = 0.1 * P2.mean()
    wg = np.array([st.w1_samples(G1[i], G2[i]) for i in range(tr.size)]) / TOL_MU
    wp = np.array([st.w1_samples(P1[i], P2[i]) for i in range(tr.size)]) / tol_p
    mgs = (G1.mean(1) - G2.mean(1)) / TOL_MU
    mg = np.abs(mgs)
    out = dict(tag=tag, uA=uA, seedA=seedA, seedB=seedB, n=n, wg=wg, wp=wp, mg=mg, mgs=mgs,
               exact_equal=bool(np.array_equal(G1, G2) and np.array_equal(P1, P2)),
               slow_c=float((G1[-1] < 0.5 * np.median(G1[-1])).mean()),
               slow_a=float((G2[-1] < 0.5 * np.median(G2[-1])).mean()))
    if save:
        out['sample_c'] = G1[-1].copy(); out['sample_a'] = G2[-1].copy()
    return out


def _mi_bits(x0, x1):
    """ラベル（等確率）と最良の閾値判定との相互情報量（ビット）と AUC。"""
    x0 = np.asarray(x0); x1 = np.asarray(x1)
    auc = float((x1[:, None] > x0[None, :]).mean() + 0.5 * (x1[:, None] == x0[None, :]).mean())
    best = 0.0
    for thr in np.unique(np.concatenate([x0, x1])):
        a = (x0 >= thr).mean(); b = (x1 >= thr).mean()      # P(判定=1 | ラベル)
        pj = np.array([[0.5 * (1 - a), 0.5 * a], [0.5 * (1 - b), 0.5 * b]])
        px = pj.sum(1, keepdims=True); py = pj.sum(0, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            mi = np.nansum(np.where(pj > 0, pj * np.log2(pj / (px * py)), 0.0))
        best = max(best, float(mi))
    return best, auc


def run_abm():
    aT = st.DEFAULTS['aT']; n = ABM['n']
    # numba のコンパイルを親で済ませてキャッシュ
    st.abm_run(st.pvec(st.DEFAULTS), 1.0, 0.2, True, 1, 100, 5.0, 10.0, 1.0, 5, 0.1, 600.0)
    jobs = []
    for s in range(40):                                   # 帰無: 単独対単独（独立な乱数）
        jobs.append(delayed(_pair)('null', aT, 0.0, False, s, 1000 + s, n))
    for nn in [1000, 3000]:                               # 有限標本の底の n 依存
        for s in range(20):
            jobs.append(delayed(_pair)('null_n%d' % nn, aT, 0.0, False, s, 1000 + s, nn))
    jobs.append(delayed(_pair)('zero_same_seed', aT, 0.0, False, 7, 7, n))        # 単独対単独、同じ乱数
    jobs.append(delayed(_pair)('zero_xeno_crn', 0.0, 2.0, True, 7, 7, n))         # 構造的ゼロ（aT=0）、乱数共通
    for s in range(10):                                   # 同、独立な乱数
        jobs.append(delayed(_pair)('xeno_indep', 0.0, 2.0, True, s, 1000 + s, n))
    levels = [0.25, 0.5, 1.0, 2.0]
    for uA in levels:
        for s in range(10):
            jobs.append(delayed(_pair)('crn', aT, uA, True, s, s, n, save=(uA == 2.0 and s == 0)))
            jobs.append(delayed(_pair)('indep', aT, uA, True, s, 1000 + s, n))
    t0 = time.time()
    R = Parallel(n_jobs=NJ)(jobs)
    wall = time.time() - t0
    res = dict(config=dict(ABM, aT=aT, n_pairs=len(R), n_runs=2 * len(R), wall_s=wall))
    late = slice(-20, None)                               # 最後の 20 記録時刻（約 2 滞留時間）

    def sel(tag, uA=None):
        return [r for r in R if r['tag'] == tag and (uA is None or r['uA'] == uA)]
    null = sel('null')
    MS = np.array([r['mgs'][-20:].mean() for r in null])
    WG = np.array([r['wg'] for r in null]); WP = np.array([r['wp'] for r in null]); MG = np.array([r['mg'] for r in null])
    nt = WG.shape[1]
    # --- 有限標本の底と n 依存
    floor = {str(n): dict(mean=float(WG.mean()), q95=float(np.quantile(WG, 0.95)))}
    for nn in [1000, 3000]:
        w = np.array([r['wg'] for r in sel('null_n%d' % nn)])
        floor[str(nn)] = dict(mean=float(w.mean()), q95=float(np.quantile(w, 0.95)))
    ns = np.array([1000, 3000, n]); fm = np.array([floor[str(x)]['mean'] for x in ns])
    res['floor'] = dict(single_time_w1_over_delta=floor,
                        loglog_slope=float(np.polyfit(np.log(ns), np.log(fm), 1)[0]),
                        protein_single_time_mean=float(WP.mean()),
                        mean_growth_single_time_mean=float(MG.mean()))
    # --- 上限の上振れ: 時刻の数 m と観測量の数
    rng = np.random.default_rng(0)
    infl = {}
    for m in [1, 5, 25, nt]:
        vals = []
        for _ in range(200):
            idx = rng.choice(nt, m, replace=False)
            vals.append(WG[:, idx].max(1).mean())
        infl[str(m)] = float(np.mean(vals))
    dn1 = WG.max(1); dn2 = np.maximum(WG.max(1), WP.max(1))
    res['sup_inflation'] = dict(mean_sup_vs_n_times=infl, ratio_101_vs_1=infl[str(nt)] / infl['1'],
                                mean_Dnull_growth_only=float(dn1.mean()), mean_Dnull_growth_and_protein=float(dn2.mean()))
    # --- 帰無較正
    boot = [np.quantile(rng.choice(dn1, dn1.size), 0.95) for _ in range(2000)]
    q95 = float(np.quantile(dn1, 0.95))
    q95_late_w = float(np.quantile(WG[:, late].mean(1), 0.95))
    q95_late_m = float(np.quantile(MG[:, late].mean(1), 0.95))
    q95_sup_m = float(np.quantile(MG.max(1), 0.95))
    ms_lo, ms_hi = [float(v) for v in np.quantile(MS, [0.025, 0.975])]
    res['null'] = dict(D_null=dn1.tolist(), q95=q95, q95_boot_ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                       C3_pass=bool(q95 <= 1.0), q95_two_observables=float(np.quantile(dn2, 0.95)),
                       q95_late_w1=q95_late_w, q95_late_mean=q95_late_m, q95_sup_mean=q95_sup_m,
                       signed_late_mean_null_interval=[ms_lo, ms_hi], signed_late_mean_null_sd=float(MS.std(ddof=1)))
    # --- 乱数共通化と構造的ゼロ
    z1 = sel('zero_same_seed')[0]; z2 = sel('zero_xeno_crn')[0]
    zx = np.array([r['wg'].max() for r in sel('xeno_indep')])
    xb, xa = _mi_bits(dn1, zx)
    res['crn'] = dict(same_seed_exact_zero=z1['exact_equal'], xeno_crn_exact_zero=z2['exact_equal'],
                      xeno_crn_D=float(z2['wg'].max()), xeno_indep_D_mean=float(zx.mean()),
                      xeno_indep_frac_above_q95=float((zx > q95).mean()), xeno_indep_bits=xb, xeno_indep_auc=xa)
    # --- 効果（平均は不変、分布は変化）と情報基準
    eff = {}
    for uA in levels:
        c = sel('crn', uA); i = sel('indep', uA)
        Dc = np.array([r['wg'].max() for r in c]); Di = np.array([r['wg'].max() for r in i])
        Lc = np.array([r['wg'][late].mean() for r in c]); Li = np.array([r['wg'][late].mean() for r in i])
        Mc = np.array([r['mg'][late].mean() for r in c]); Mi = np.array([r['mg'][late].mean() for r in i])
        Ms = np.array([r['mg'].max() for r in i])
        Sg = np.array([r['mgs'][late].mean() for r in i]); Sc = np.array([r['mgs'][late].mean() for r in c])
        bits_sup, auc_sup = _mi_bits(dn1, Di)
        bits_one, auc_one = _mi_bits(WG[:, -1], np.array([r['wg'][-1] for r in i]))
        bits_mean, auc_mean = _mi_bits(MG[:, late].mean(1), Mi)
        eff[str(uA)] = dict(
            D_crn_mean=float(Dc.mean()), D_crn_sd=float(Dc.std(ddof=1)),
            D_indep_mean=float(Di.mean()), D_indep_sd=float(Di.std(ddof=1)),
            late_w1_crn_mean=float(Lc.mean()), late_w1_crn_sd=float(Lc.std(ddof=1)),
            late_w1_indep_mean=float(Li.mean()), late_w1_indep_sd=float(Li.std(ddof=1)),
            frac_D_above_q95=float((Di > q95).mean()), frac_D_above_1=float((Di > 1).mean()),
            frac_late_w1_above_null=float((Li > q95_late_w).mean()),
            late_mean_indep=float(Mi.mean()), late_mean_crn=float(Mc.mean()),
            signed_late_mean_indep=float(Sg.mean()), signed_late_mean_indep_se=float(Sg.std(ddof=1) / np.sqrt(Sg.size)),
            signed_late_mean_crn=float(Sc.mean()), signed_late_mean_crn_se=float(Sc.std(ddof=1) / np.sqrt(Sc.size)),
            frac_signed_mean_outside_null=float(((Sg < ms_lo) | (Sg > ms_hi)).mean()),
            frac_late_mean_above_null=float((Mi > q95_late_m).mean()),
            sup_mean_indep=float(Ms.mean()), frac_sup_mean_above_null=float((Ms > q95_sup_m).mean()),
            bits_sup_w1=bits_sup, auc_sup_w1=auc_sup, bits_single_time_w1=bits_one, auc_single_time_w1=auc_one,
            bits_late_mean=bits_mean, auc_late_mean=auc_mean,
            slow_frac_c=float(np.mean([r['slow_c'] for r in c])), slow_frac_a=float(np.mean([r['slow_a'] for r in c])))
        # 対応する構造化 ODE（プロトコル II、同じ aT、終端）
        p = st.pvec(st.DEFAULTS)
        Y = st.run_protocol_II(p, (uA, ABM['uB']), np.array([0.0, ABM['t_end']]))
        O = st.observe(Y, p, ABM['uB'])[-1]
        eff[str(uA)]['ode_terminal_w1'] = float(O[2] / TOL_MU)
        eff[str(uA)]['ode_terminal_mean'] = float(abs(O[0] - O[1]) / TOL_MU)
    res['effects'] = eff
    res['info_note'] = ('bits: ラベル（単独か結合か、等確率）と、独立な単独参照に対する統計量の最良閾値判定との相互情報量（最大 1）。'
                        '帰無 40 対・各活動 10 対の標本内での値で、上向きに偏る。')
    # --- V9: W1 の実装の照合
    sv = [r for r in R if 'sample_c' in r][0]
    import ot
    from scipy.stats import wasserstein_distance
    x = sv['sample_c']; y = sv['sample_a']
    own = st.w1_samples(x, y); sp = wasserstein_distance(x, y)
    o1 = float(ot.wasserstein_1d(x, y, p=1)); o2 = float(ot.emd2_1d(x, y, metric='minkowski', p=1))
    rr = np.random.default_rng(1); dmax = 0.0
    for _ in range(200):
        a = rr.uniform(0, 1, 2); b = rr.uniform(0, 1, 2); wa = rr.uniform(0.01, 1, 2); wb = rr.uniform(0.01, 1, 2)
        dmax = max(dmax, abs(st.w1_discrete(a, wa, b, wb) - wasserstein_distance(a, b, wa, wb)))
    res['V9'] = dict(own=float(own), scipy=float(sp), pot_wasserstein_1d=o1, pot_emd2_1d=o2,
                     max_rel_err=float(max(abs(own - sp), abs(own - o1), abs(own - o2)) / sp),
                     discrete_vs_scipy_max_abs_err=float(dmax))
    hist_bins = np.linspace(0, 1.5 * np.quantile(y, 0.995), 61)
    res['hist'] = dict(bins=(hist_bins / K).tolist(), coupled=np.histogram(x, hist_bins, density=True)[0].tolist(),
                       alone=np.histogram(y, hist_bins, density=True)[0].tolist())
    res['series'] = dict(t=(np.arange(nt) * ABM['rec_every'] * ABM['dt'] / TRES).tolist(),
                         null_w1_mean=WG.mean(0).tolist(), null_w1_q95=np.quantile(WG, 0.95, axis=0).tolist(),
                         crn_w1_uA2=np.mean([r['wg'] for r in sel('crn', 2.0)], 0).tolist(),
                         indep_w1_uA2=np.mean([r['wg'] for r in sel('indep', 2.0)], 0).tolist(),
                         indep_mean_uA2=np.mean([r['mg'] for r in sel('indep', 2.0)], 0).tolist())
    return res


# ================================================================ 図（結果ファイルからのみ）
def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = json.load(open(os.path.join(OUT, 'summary.json')))
    o = S['ode']; a = S['abm']
    uA = np.array(o['grid']['uA']); uB = np.array(o['grid']['uB'])
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    # (a) 定常: 平均と W1
    x = ax[0, 0]
    w = np.array(o['static']['w1']); m = np.array(o['static']['mean'])
    x.plot(uA, w[:, 4], 'o-', color='#b5413c', label='W1 of growth-rate distribution')
    x.plot(uA, np.array(o['static']['shape'])[:, 4], 'x--', color='#555555', label='shape term')
    x.plot(uA, np.maximum(m[:, 4], 1e-17), 's-', color='#2c6fa6', label='|Δ mean growth rate|')
    x.axhline(1, color='k', ls=':', lw=1); x.axhline(1e-6, color='#2c6fa6', ls=':', lw=1)
    x.set_yscale('log'); x.set_ylim(1e-17, 30)
    x.set_xlabel('sender activity u_A (steady state, u_B = %.2f)' % uB[4]); x.set_ylabel('deviation (tolerances)')
    x.set_title('(a) steady state: mean pinned at k, distribution moves', fontsize=9); x.legend(fontsize=8, loc='center right')
    # (b) プロトコル I の動的マップ（W1 の上限）
    x = ax[0, 1]
    M = np.array(o['dynamic']['I']['w1']['sup'])
    im = x.pcolormesh(uB, uA, M, shading='nearest', cmap='YlOrRd')
    x.contour(uB, uA, M, levels=[1.0], colors='k', linewidths=1.2)
    x.plot(o['grid']['nominal'][1], o['grid']['nominal'][0], 'k+', ms=12)
    fl = o['dynamic']['I']['w1']['four_layer']
    x.set_title('(b) protocol I, sup_t W1/δ: M0=%.2f, M_A=%.2f, M_B=%.2f, M_AB=%.2f' % (fl['M0'], fl['M_A'], fl['M_B'], fl['M_AB']), fontsize=9)
    x.set_xlabel('receiver load u_B'); x.set_ylabel('sender activity u_A'); fig.colorbar(im, ax=x)
    # (c) 履歴の時系列（双安定、パルス）
    x = ax[0, 2]
    c = [r for r in o['memory'] if 'series' in r and r['model'] == 'bistable' and r['kind'] == 'pulse' and r['par'] == [2.0, 2.0]][0]
    mo = [r for r in o['memory'] if 'series' in r and r['model'] == 'monostable'][0]
    s = c['series']
    x.plot(s['t'], s['tx'], color='#7a5195', label='toxin exposure / calibrated tol. (bistable)')
    x.plot(s['t'], s['w1'], color='#b5413c', label='W1/δ (bistable)')
    x.plot(s['t'], np.maximum(s['mean'], 1e-12), color='#2c6fa6', label='|Δ mean|/δ (bistable)')
    x.plot(mo['series']['t'], mo['series']['w1'], color='#b5413c', ls='--', label='W1/δ (monostable, pulse u=4, 2 res.)')
    x.plot(mo['series']['t'], mo['series']['tx'], color='#7a5195', ls='--', lw=0.8)
    x.axhline(1, color='k', ls=':', lw=1); x.set_yscale('log'); x.set_ylim(1e-4, 100)
    x.set_xlabel('time (residence times)'); x.set_title('(c) memory after a pulse of the sender (u_A 0→2→0, 2 res. times)', fontsize=9)
    x.legend(fontsize=7, loc='center right')
    # (d) 記憶時間
    x = ax[1, 0]
    for model, col in [('monostable', '#2c6fa6'), ('bistable', '#b5413c')]:
        xs = [r for r in o['memory'] if r['model'] == model and r['peak_w1'] > 1]
        x.scatter([r['peak_tx'] for r in xs], [r['memory_after_tx'] for r in xs], c=col, s=26,
                  marker='o', label=model + ' (after sender exposure returns)')
        xe = [r for r in xs if r['memory_after_env'] is not None]
        x.scatter([r['peak_tx'] for r in xe], [r['memory_after_env'] for r in xe], facecolors='none', edgecolors=col, s=60,
                  marker='s', label=model + ' (after all env. returns)')
    x.axhline(1, color='k', ls=':', lw=1); x.set_xscale('log'); x.set_yscale('log'); x.set_ylim(0.2, 80)
    x.set_xlabel('peak toxin exposure (calibrated tolerances)'); x.set_ylabel('W1/δ > 1 persists (residence times)')
    x.set_title('(d) memory time; top = censored at the 40-residence horizon', fontsize=9); x.legend(fontsize=7)
    # (e) 帰無較正
    x = ax[1, 1]
    dn = np.array(a['null']['D_null'])
    x.hist(dn, bins=15, color='#999999', label='D_null: alone vs alone (40 pairs)')
    x.axvline(a['null']['q95'], color='k', ls='--', label='95 %% quantile = %.3f' % a['null']['q95'])
    cols = ['#f1b6a1', '#e3795f', '#b5413c', '#6d1f1c']
    for (u, e), col in zip(a['effects'].items(), cols):
        x.axvline(e['D_indep_mean'], color=col, label='coupled, u_A=%s: D=%.2f (mean Δ=%.3f)' % (u, e['D_indep_mean'], e['late_mean_indep']))
    x.axvline(1, color='k', ls=':', lw=1); x.set_xscale('log')
    x.set_xlabel('sup_t W1/δ of growth rate, 10^4 cells'); x.set_title('(e) agent-based: null calibration'); x.legend(fontsize=7)
    # (f) 有限標本の底と上振れ
    x = ax[1, 2]
    f = a['floor']['single_time_w1_over_delta']
    ns = sorted(int(k) for k in f)
    x.loglog(ns, [f[str(n)]['mean'] for n in ns], 'o-', color='#2c6fa6', label='floor, one time point (slope %.2f)' % a['floor']['loglog_slope'])
    x.set_xlabel('cells per sample'); x.set_ylabel('null W1/δ')
    x2 = x.twiny(); si = a['sup_inflation']['mean_sup_vs_n_times']
    ms = sorted(int(k) for k in si)
    x2.loglog(ms, [si[str(m)] for m in ms], 's--', color='#b5413c', label='sup over m time points (10^4 cells)')
    x2.set_xlabel('number of time points in the supremum', color='#b5413c')
    h1, l1 = x.get_legend_handles_labels(); h2, l2 = x2.get_legend_handles_labels()
    x.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper center'); x.set_title('(f) finite-sample floor and inflation of the supremum', y=1.12, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    if '--fig' not in sys.argv:
        t0 = time.time(); ode = run_ode(); t1 = time.time(); abm = run_abm(); t2 = time.time()
        S = dict(experiment='E5', date='2026-12-13', tol_mu=TOL_MU, ode=ode, abm=abm,
                 wall=dict(ode_s=t1 - t0, abm_s=t2 - t1),
                 defaults=dict(monostable=st.DEFAULTS, bistable=st.BISTABLE))
        json.dump(_clean(S), open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    figure()


if __name__ == '__main__':
    main()
