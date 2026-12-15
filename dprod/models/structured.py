"""Tier 2: 表現型構造化 ODE とエージェントベース確率モデル（実験 E5 専用、自己完結）。

(a) 構造化 ODE
    受け手 B を成長型 g と低成長型 s に分ける。死亡なし。
      mu_g = mu0 (1-u_B) S/(K+S),   mu_s = phi mu_g
      a    = a0 + a1 Q^h/(KQ^h+Q^h) + aT Tx/(KT+Tx)      (g->s)
      dNg  = (mu_g - k - a) Ng + b Ns
      dNs  = (mu_s - k - b) Ns + a Ng
      dS   = k (Sin - S) - (mu_g Ng + mu_s Ns)/Y
      dQ   = k Ns - k Q                (受け手自身の自己誘導物質。a1=0 なら無関係)
    送り手 A（v1 型、私有基質 X、取り込み容量は固定）:
      qX = V X/(KX+X),  dX = k (Xin - X) - NA qX,  dNA = (YA qX - mA - k) NA
      dTx = yT u_A NA - k Tx           (活動 u_A = 切り替え誘導物質の分泌)
    単独基準 (Sa, Nga, Nsa, Qa) は同じ右辺関数を Tx=0 で呼び、結合系と 1 回の積分で同時に解く。
    送り手は単独ブロックの状態に構造的に存在しない。

(b) エージェントベース: n 細胞、tau-leap、分裂時の二項分配、Moran 型再標本化、環境は ODE。
"""
import math
import numpy as np
from numba import njit
from scipy.integrate import odeint
from scipy.optimize import fsolve

# ---------------------------------------------------------------- 既定値（すべて仮定）
K_DIL = 1.0 / 600.0
_QX = (K_DIL + 2e-4) / 2.5e-4            # 送り手の定常取り込み (k+mA)/YA = 7.4667
_XS = _QX * 1.0 / (20.0 - _QX)           # 定常 X
NA_STAR = K_DIL * (20.0 - _XS) / _QX     # 送り手単独の定常密度 4.33e-3

DEFAULTS = dict(
    k=K_DIL, mu0=0.01, K=0.05, Y=0.5, Sin=2.0,
    phi=0.1,            # 低成長型の成長率の比
    a0=1e-4, b=5e-4,    # 基底の切り替え率 (1/min)
    a1=0.0, KQ=0.3, hQ=4.0,       # 正のフィードバック（双安定版で a1>0）
    aT=3e-4, KT=1.0,              # 毒素による切り替え誘導
    Xin=20.0, V=20.0, KX=1.0, YA=2.5e-4, mA=2e-4,
    yT=K_DIL / NA_STAR,           # Tx*(u_A) = u_A（KT 単位）になるよう規格化
)
BISTABLE = dict(DEFAULTS, a0=5e-5, b=2e-4, a1=5e-3, KQ=0.3, hQ=4.0, aT=1.5e-3)

PKEYS = ['k', 'mu0', 'K', 'Y', 'Sin', 'phi', 'a0', 'b', 'a1', 'KQ', 'hQ', 'aT', 'KT',
         'Xin', 'V', 'KX', 'YA', 'mA', 'yT']


def pvec(d):
    return np.array([d[k] for k in PKEYS], dtype=np.float64)


# ---------------------------------------------------------------- 右辺
@njit(cache=True)
def _recv(S, Ng, Ns, Q, Tx, uB, p, out, o):
    k = p[0]; mu0 = p[1]; K = p[2]; Y = p[3]; Sin = p[4]; phi = p[5]
    a0 = p[6]; b = p[7]; a1 = p[8]; KQ = p[9]; hQ = p[10]; aT = p[11]; KT = p[12]
    Sp = S if S > 0.0 else 0.0
    Qp = Q if Q > 0.0 else 0.0
    Tp = Tx if Tx > 0.0 else 0.0
    mug = mu0 * (1.0 - uB) * Sp / (K + Sp)
    mus = phi * mug
    qh = Qp ** hQ
    a = a0 + a1 * qh / (KQ ** hQ + qh) + aT * Tp / (KT + Tp)
    out[o] = k * (Sin - S) - (mug * Ng + mus * Ns) / Y
    out[o + 1] = (mug - k - a) * Ng + b * Ns
    out[o + 2] = (mus - k - b) * Ns + a * Ng
    out[o + 3] = k * Ns - k * Q


@njit(cache=True)
def rhs(t, y, p, uA, uB):
    """状態: 0 S,1 Ng,2 Ns,3 Q | 4 X,5 NA,6 Tx | 7 Sa,8 Nga,9 Nsa,10 Qa"""
    d = np.empty(11)
    _recv(y[0], y[1], y[2], y[3], y[6], uB, p, d, 0)
    k = p[0]; Xin = p[13]; V = p[14]; KX = p[15]; YA = p[16]; mA = p[17]; yT = p[18]
    X = y[4] if y[4] > 0.0 else 0.0
    qX = V * X / (KX + X)
    d[4] = k * (Xin - y[4]) - y[5] * qX
    d[5] = (YA * qX - mA - k) * y[5]
    d[6] = yT * uA * y[5] - k * y[6]
    _recv(y[7], y[8], y[9], y[10], 0.0, uB, p, d, 7)
    return d


@njit(cache=True)
def rhs_clamp(t, y, p, Tx, uB):
    """受け手単独に毒素 Tx を外部入力として固定して与える（曝露較正・チューブ試験用）。"""
    d = np.empty(4)
    _recv(y[0], y[1], y[2], y[3], Tx, uB, p, d, 0)
    return d


RTOL, ATOL = 1e-10, 1e-13


def integrate(y0, t, p, uA, uB):
    return odeint(rhs, y0, t, args=(p, uA, uB), tfirst=True, rtol=RTOL, atol=ATOL, mxstep=200000)


# ---------------------------------------------------------------- 定常状態
def alone_ss(p, uB, Tx=0.0, start=None, tres=150.0):
    """受け手単独の定常状態（低 s 分率の枝を宣言アトラクタとする）。長時間積分のあと Newton で磨く。"""
    if start is None:
        start = np.array([0.02, 0.95, 0.03, 0.03])
    t = np.array([0.0, tres * 600.0])
    y = odeint(rhs_clamp, start, t, args=(p, Tx, uB), tfirst=True, rtol=RTOL, atol=ATOL, mxstep=500000)[-1]
    sol, info, ier, _ = fsolve(lambda z: rhs_clamp(0.0, z, p, Tx, uB), y, xtol=1e-14, full_output=True)
    if ier == 1 and np.all(sol > 0) and np.max(np.abs(sol - y) / (np.abs(y) + 1e-12)) < 1e-3:
        y = sol
    return y


def sender_ss(p):
    k = p[0]; Xin = p[13]; V = p[14]; KX = p[15]; YA = p[16]; mA = p[17]
    q = (k + mA) / YA
    X = q * KX / (V - q)
    return X, k * (Xin - X) / q


def coupled_ss(p, uA, uB, tres=200.0):
    """結合平衡 := プロトコル II（alpha=1）の omega 極限。長時間積分のあと Newton で磨く。"""
    ya = alone_ss(p, uB)
    X, NA = sender_ss(p)
    y0 = np.concatenate([ya, [p[13], NA, 0.0], ya])
    y = integrate(y0, np.array([0.0, tres * 600.0]), p, uA, uB)[-1]
    sol, info, ier, _ = fsolve(lambda z: rhs(0.0, z, p, uA, uB), y, xtol=1e-14, full_output=True)
    if ier == 1 and np.all(sol[:3] > 0) and np.max(np.abs(sol - y) / (np.abs(y) + 1e-12)) < 1e-3:
        y = sol
    return y


# ---------------------------------------------------------------- 分布と W1（厳密）
@njit(cache=True)
def w1_discrete(x1, w1, x2, w2):
    """離散分布 (原子 x, 重み w) どうしの 1 次 Wasserstein 距離 = ∫|F1-F2|dx。"""
    n1 = x1.size; n2 = x2.size
    xs = np.empty(n1 + n2); d = np.empty(n1 + n2)
    s1 = w1.sum(); s2 = w2.sum()
    for i in range(n1):
        xs[i] = x1[i]; d[i] = w1[i] / s1
    for i in range(n2):
        xs[n1 + i] = x2[i]; d[n1 + i] = -w2[i] / s2
    o = np.argsort(xs)
    tot = 0.0; c = 0.0
    for j in range(n1 + n2 - 1):
        c += d[o[j]]
        tot += abs(c) * (xs[o[j + 1]] - xs[o[j]])
    return tot


@njit(cache=True)
def dist_terms(mug_c, mus_c, Ng_c, Ns_c, mug_a, mus_a, Ng_a, Ns_a):
    """(平均_c, 平均_a, W1, 形状項=中心化した分布の W1)。"""
    x1 = np.array([mug_c, mus_c]); w1 = np.array([Ng_c, Ns_c])
    x2 = np.array([mug_a, mus_a]); w2 = np.array([Ng_a, Ns_a])
    m1 = (x1 * w1).sum() / w1.sum(); m2 = (x2 * w2).sum() / w2.sum()
    W = w1_discrete(x1, w1, x2, w2)
    Wc = w1_discrete(x1 - m1, w1, x2 - m2, w2)
    return m1, m2, W, Wc


@njit(cache=True)
def observe(Yt, p, uB):
    """軌道 (nt, 11) から列: 0 mean_c, 1 mean_a, 2 W1, 3 shape, 4 N_c, 5 N_a, 6 S_c, 7 S_a,
    8 Tx, 9 fs_c, 10 fs_a, 11 mug_c, 12 mug_a"""
    nt = Yt.shape[0]
    out = np.empty((nt, 13))
    mu0 = p[1]; K = p[2]; phi = p[5]
    for i in range(nt):
        y = Yt[i]
        Sc = max(y[0], 0.0); Sa = max(y[7], 0.0)
        mgc = mu0 * (1 - uB) * Sc / (K + Sc); mga = mu0 * (1 - uB) * Sa / (K + Sa)
        m1, m2, W, Wc = dist_terms(mgc, phi * mgc, y[1], y[2], mga, phi * mga, y[8], y[9])
        out[i, 0] = m1; out[i, 1] = m2; out[i, 2] = W; out[i, 3] = Wc
        out[i, 4] = y[1] + y[2]; out[i, 5] = y[8] + y[9]
        out[i, 6] = y[0]; out[i, 7] = y[7]; out[i, 8] = y[6]
        out[i, 9] = y[2] / (y[1] + y[2]); out[i, 10] = y[9] / (y[8] + y[9])
        out[i, 11] = mgc; out[i, 12] = mga
    return out


def scores(O, tol_mu, tol_N, tol_S):
    """許容幅で正規化した時系列: mean, W1, shape, pop, env(S)。"""
    return dict(mean=np.abs(O[:, 0] - O[:, 1]) / tol_mu, w1=O[:, 2] / tol_mu, shape=O[:, 3] / tol_mu,
                pop=np.abs(O[:, 4] - O[:, 5]) / tol_N, envS=np.abs(O[:, 6] - O[:, 7]) / tol_S)


# ---------------------------------------------------------------- プロトコル
def run_protocol_I(p, u0, u, t, yeq=None):
    """steady_step: 結合平衡 (u0) と単独定常 (uB0) から (uA,uB) へステップ。1 回の積分。"""
    if yeq is None:
        yeq = coupled_ss(p, u0[0], u0[1])
    y0 = yeq.copy()
    y0[7:11] = alone_ss(p, u0[1])
    return integrate(y0, t, p, u[0], u[1])


def run_protocol_II(p, u, t, alpha=1.0, sender_fed=True):
    """invasion: 受け手は単独定常 (uB)、送り手は細胞だけを alpha NA* で加える。
    sender_fed=False は送り手の基質が流入培地にない（定着できない侵入者）。"""
    ya = alone_ss(p, u[1])
    _, NA = sender_ss(p)
    q = p.copy()
    if not sender_fed:
        q[13] = 0.0
    y0 = np.concatenate([ya, [q[13], alpha * NA, 0.0], ya])
    return integrate(y0, t, q, u[0], u[1])


def run_pulse(p, uB, u_lo, u_hi, t_on, t, yeq=None):
    """結合平衡 (u_lo) から、u_A を t_on 分だけ u_hi にして u_lo に戻す。t は 0 始まりの出力時刻。"""
    if yeq is None:
        yeq = coupled_ss(p, u_lo, uB)
    y0 = yeq.copy(); y0[7:11] = alone_ss(p, uB)
    t1 = t[t <= t_on]; t2 = t[t > t_on]
    ta = np.concatenate([t1, [t_on]]) if (t1.size == 0 or t1[-1] < t_on) else t1
    Y1 = integrate(y0, ta, p, u_hi, uB)
    Y2 = integrate(Y1[-1], np.concatenate([[t_on], t2]), p, u_lo, uB)
    return np.vstack([Y1[:t1.size], Y2[1:]])


def calibrate_tx(p, uB, tol_mu, hi=50.0):
    """曝露較正許容幅: 受け手単独に一定の Tx を与えたとき定常の W1/δ が 1 に達する最小の Tx。"""
    ya = alone_ss(p, uB)
    mu0 = p[1]; K = p[2]; phi = p[5]

    def w(Tx):
        y = alone_ss(p, uB, Tx=Tx, start=ya)
        mgc = mu0 * (1 - uB) * y[0] / (K + y[0]); mga = mu0 * (1 - uB) * ya[0] / (K + ya[0])
        return dist_terms(mgc, phi * mgc, y[1], y[2], mga, phi * mga, ya[1], ya[2])[2] / tol_mu
    lo = 0.0
    if w(hi) < 1.0:
        return float('inf')
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if w(mid) >= 1.0:
            hi = mid
        else:
            lo = mid
    return hi


# ================================================================ (b) エージェントベース
@njit(cache=True)
def _pois_inv(lam, u):
    """1 個の一様乱数から Poisson(lam)（逆関数法、lam は小さい）。"""
    pk = math.exp(-lam); c = pk; n = 0
    while u > c and n < 1000:
        n += 1
        pk *= lam / n
        c += pk
    return n


@njit(cache=True)
def _binom_half_inv(n, u):
    """1 個の一様乱数から Binomial(n, 1/2)（逆関数法）。"""
    if n <= 0:
        return 0
    pk = 0.5 ** n; c = pk; j = 0
    while u > c and j < n:
        pk *= (n - j) / (j + 1.0)
        j += 1
        c += pk
    return j


@njit(cache=True)
def abm_run(p, uA, uB, coupled, seed, n, t_burn, t_end, dt, rec_every, rp, P0):
    """n 細胞のエージェントベース実行。

    細胞: 型 (0=g,1=s)、モジュール蛋白質の個数 pc、大きさ v。
      mu_i = mu0 (1-uB) S/(K+S) * (phi if s) / (1 + pc/P0)
    1 ステップ (dt) ごとに細胞 1 個あたり必ず 4 個の一様乱数を引く（切替・産生・分配・置換先）。
    したがって同じ seed の 2 実行は乱数が (ステップ, 細胞) 単位で同期する（乱数共通化）。
    分裂: v>=2 で半分にし、蛋白質を二項分配、娘は無作為な細胞を置き換える（Moran、個体数一定）。
    環境 (S, 密度 N, 送り手 X, NA, Tx) は ODE（Euler、1 ステップを 10 分割）。
    送り手は t=0 に細胞だけ NA* で加わる（プロトコル II）。coupled=False では送り手の状態を持たない。
    戻り値: 記録時刻、成長率標本 (nrec, n)、蛋白質標本 (nrec, n)、環境 (nrec, 4: S, N, Tx, 平均成長率)
    """
    np.random.seed(seed)
    k = p[0]; mu0 = p[1]; K = p[2]; Y = p[3]; Sin = p[4]; phi = p[5]
    a0 = p[6]; b = p[7]; aT = p[11]; KT = p[12]
    Xin = p[13]; V = p[14]; KX = p[15]; YA = p[16]; mA = p[17]; yT = p[18]
    typ = np.zeros(n, np.int64); pc = np.zeros(n, np.int64); v = np.empty(n)
    f0 = a0 / (a0 + b + (1 - phi) * k)
    for i in range(n):
        typ[i] = 1 if np.random.random() < f0 else 0
        pc[i] = np.random.poisson(rp / k)
        v[i] = 2.0 ** np.random.random()
    S = K * k / (mu0 * (1 - uB) - k) * 1.2
    N = Y * (Sin - S)
    X = 0.0; NA = 0.0; Tx = 0.0
    nb = int(round(t_burn / dt)); ne = int(round(t_end / dt))
    nrec = ne // rec_every + 1
    tr = np.empty(nrec); G = np.empty((nrec, n)); Pm = np.empty((nrec, n)); E = np.empty((nrec, 4))
    nsub = 10; h = dt / nsub
    ir = 0
    for step in range(-nb, ne + 1):
        if step == 0 and coupled:
            X = Xin; NA = k * (Xin - (k + mA) / YA * KX / (V - (k + mA) / YA)) / ((k + mA) / YA)
        # --- 集団平均（S に依らない因子）
        gsum = 0.0
        for i in range(n):
            gsum += (phi if typ[i] == 1 else 1.0) / (1.0 + pc[i] / P0)
        gbar = gsum / n
        base = mu0 * (1 - uB) * S / (K + S)
        if step >= 0 and step % rec_every == 0:
            tr[ir] = step * dt
            for i in range(n):
                G[ir, i] = base * (phi if typ[i] == 1 else 1.0) / (1.0 + pc[i] / P0)
                Pm[ir, i] = pc[i]
            E[ir, 0] = S; E[ir, 1] = N; E[ir, 2] = Tx; E[ir, 3] = base * gbar
            ir += 1
        if step == ne:
            break
        # --- 細胞（S, Tx はステップ始めの値）
        a = a0 + aT * Tx / (KT + Tx)
        pa = a * dt; pb = b * dt; lam = rp * dt
        for i in range(n):
            u1 = np.random.random(); u2 = np.random.random()
            u3 = np.random.random(); u4 = np.random.random()
            if typ[i] == 0:
                if u1 < pa:
                    typ[i] = 1
            else:
                if u1 < pb:
                    typ[i] = 0
            pc[i] += _pois_inv(lam, u2)
            mui = base * (phi if typ[i] == 1 else 1.0) / (1.0 + pc[i] / P0)
            v[i] *= math.exp(mui * dt)
            if v[i] >= 2.0:
                v[i] *= 0.5
                pd = _binom_half_inv(pc[i], u3)
                pc[i] -= pd
                j = int(u4 * n)
                if j >= n:
                    j = n - 1
                typ[j] = typ[i]; pc[j] = pd; v[j] = v[i]
        # --- 環境
        for _ in range(nsub):
            mubar = mu0 * (1 - uB) * S / (K + S) * gbar
            dS = k * (Sin - S) - mubar * N / Y
            dN = (mubar - k) * N
            if coupled and step >= 0:
                qX = V * X / (KX + X)
                dX = k * (Xin - X) - NA * qX
                dNA = (YA * qX - mA - k) * NA
                dTx = yT * uA * NA - k * Tx
                X += h * dX; NA += h * dNA; Tx += h * dTx
            S += h * dS; N += h * dN
            if S < 0.0:
                S = 0.0
    return tr, G, Pm, E


@njit(cache=True)
def w1_samples(x, y):
    """同じ大きさの 2 標本の W1 = 順序統計量の差の絶対値の平均。"""
    xs = np.sort(x); ys = np.sort(y)
    return np.abs(xs - ys).mean()
