"""Tier 0：解析可能な最小モデルを含む一般ケモスタット群集モデル。

世界（world）の状態 = [資源 R(nR), 化学種 Q(nQ), 密度 N(n)]。
不在の員は mask=0 とし、その方程式を評価せず寄与も計算しない（構造的に外す）。
単独基準と結合系は複数の世界を 1 本の状態ベクトルに積んで同時に積分する。

員 i の成長率（gross）:
    mu_i = inh_i * [ mu0_i (1 - load_i u_i) g_i(R) + sum_r Yp_ir q_ir ] - maint_i
    g_i  = min_r または prod_r の Monod（ess_ir=1 の資源）
    q_ir = cap_ir * a_i * R_r/(Kp_ir + R_r),  a_i = u_i（capact_i=1）または 1
    inh_i = 1 / (1 + sum_q Qeff_q / KI_iq)
    death_i = sum_q kd_iq Qeff_q + sum_j kappa_ij N_j
PM1〜PM4 はこの特殊例。
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

P0 = namedtuple("P0", [
    "k", "Rin", "mu0", "load", "ess", "K", "c", "sig", "liebig",
    "cap", "capact", "Kp", "Yp", "prim", "maint",
    "KI", "kd", "kappa",
    "produ", "prodq", "prodmu", "prodR",
    "deg", "degact", "Kdeg", "convto", "convy", "convcons",
    "acid", "nRQn",
])
# acid = [ia, ib, beta, Kb, mode, tgt]（ia<0 なら緩衝なし。mode=1 はタービドスタット）、nRQn = [nR, nQ, n]


def make_par(n, nR, nQ, k=1 / 600.0):
    z = np.zeros
    return dict(
        k=float(k), Rin=z(nR), mu0=z(n), load=z(n), ess=z((n, nR)), K=np.ones((n, nR)),
        c=z((n, nR)), sig=z((n, nR)), liebig=np.ones(n),
        cap=z((n, nR)), capact=z(n), Kp=np.ones((n, nR)), Yp=z((n, nR)), prim=z((n, nR)), maint=z(n),
        KI=np.full((n, nQ), np.inf), kd=z((n, nQ)), kappa=z((n, n)),
        produ=z((n, nQ)), prodq=z((n, nQ)), prodmu=z((n, nQ)), prodR=z((n, nR)),
        deg=z((n, nQ)), degact=np.ones(n), Kdeg=np.ones((n, nQ)), convto=-np.ones((n, nQ)),
        convy=z((n, nQ)), convcons=np.ones((n, nQ)),
        acid=np.array([-1.0, -1.0, 0.0, 1e-3, 0.0, -1.0]), nRQn=np.array([nR, nQ, n], dtype=np.int64),
    )


def freeze(d):
    return P0(**{f: (np.ascontiguousarray(d[f]) if isinstance(d[f], np.ndarray) else d[f]) for f in P0._fields})


@njit(cache=True)
def _qeff(Q, p, Qe):
    nQ = p.nRQn[1]
    for q in range(nQ):
        Qe[q] = Q[q] if Q[q] > 0.0 else 0.0
    ia = int(p.acid[0])
    if ia >= 0:
        ib = int(p.acid[1])
        net = Qe[ia]
        if ib >= 0:
            net -= Qe[ib]
        beta = p.acid[2]
        Kb = p.acid[3]
        netp = net if net > 0.0 else 0.0
        b = net - beta - Kb
        Qe[ia] = 0.5 * (b + np.sqrt(b * b + 4.0 * Kb * netp))


@njit(cache=True)
def _rates(i, R, Qe, N, u, mask, p, upt):
    """員 i の (mu, death, qprim)。upt[r] に資源 r の単位バイオマスあたり消費を入れる。"""
    nR = p.nRQn[0]
    nQ = p.nRQn[1]
    n = p.nRQn[2]
    ui = u[i]
    inh = 0.0
    death = 0.0
    for q in range(nQ):
        inh += Qe[q] / p.KI[i, q]
        death += p.kd[i, q] * Qe[q]
    inh = 1.0 / (1.0 + inh)
    for j in range(n):
        if mask[j] != 0 and p.kappa[i, j] != 0.0:
            death += p.kappa[i, j] * N[j]
    g = 1.0
    first = True
    for r in range(nR):
        upt[r] = 0.0
        if p.ess[i, r] != 0.0:
            Rp = R[r] if R[r] > 0.0 else 0.0
            mon = Rp / (p.K[i, r] + Rp)
            if p.liebig[i] != 0.0:
                if first or mon < g:
                    g = mon
            else:
                g *= mon
            first = False
    mum = 0.0
    if p.mu0[i] > 0.0 and not first:
        mum = inh * p.mu0[i] * (1.0 - p.load[i] * ui) * g
    a = ui if p.capact[i] != 0.0 else 1.0
    mup = 0.0
    qprim = 0.0
    for r in range(nR):
        if p.ess[i, r] != 0.0:
            upt[r] += mum * p.c[i, r] * (1.0 + p.sig[i, r] * ui)
        if p.cap[i, r] != 0.0:
            Rp = R[r] if R[r] > 0.0 else 0.0
            qr = p.cap[i, r] * a * Rp / (p.Kp[i, r] + Rp)
            upt[r] += qr
            mup += p.Yp[i, r] * qr
            if p.prim[i, r] != 0.0:
                qprim += qr
    mu = mum + inh * mup - p.maint[i]
    return mu, death, qprim


@njit(cache=True)
def rhs_world(y, dy, u, mask, p):
    nR = p.nRQn[0]
    nQ = p.nRQn[1]
    n = p.nRQn[2]
    R = y[:nR]
    Q = y[nR:nR + nQ]
    N = y[nR + nQ:]
    Qe = np.empty(nQ)
    _qeff(Q, p, Qe)
    upt = np.empty(nR)
    k = p.k
    mode = int(p.acid[4])
    if mode == 1:
        # タービドスタット：対象員（不在なら存在する員の合計）の密度が一定になるよう希釈率を決める
        tgt = int(p.acid[5])
        if tgt >= 0 and mask[tgt] != 0:
            mu, death, qprim = _rates(tgt, R, Qe, N, u, mask, p, upt)
            k = mu - death
        else:
            num = 0.0
            den = 0.0
            for i in range(n):
                if mask[i] != 0:
                    mu, death, qprim = _rates(i, R, Qe, N, u, mask, p, upt)
                    num += (mu - death) * N[i]
                    den += N[i]
            k = num / den if den > 0.0 else p.k
    for r in range(nR):
        dy[r] = k * (p.Rin[r] - R[r])
    for q in range(nQ):
        dy[nR + q] = -k * Q[q]
    for i in range(n):
        if mask[i] == 0:
            dy[nR + nQ + i] = 0.0
            continue
        mu, death, qprim = _rates(i, R, Qe, N, u, mask, p, upt)
        Ni = N[i]
        dy[nR + nQ + i] = (mu - k - death) * Ni
        for r in range(nR):
            if upt[r] != 0.0:
                dy[r] -= upt[r] * Ni
            if p.prodR[i, r] != 0.0:
                dy[r] += p.prodR[i, r] * u[i] * Ni
        mug = mu + p.maint[i]
        for q in range(nQ):
            pr = p.produ[i, q] * u[i] + p.prodq[i, q] * qprim + p.prodmu[i, q] * mug
            if pr != 0.0:
                dy[nR + q] += pr * Ni
            if p.deg[i, q] != 0.0:
                Qp = Q[q] if Q[q] > 0.0 else 0.0
                a = u[i] if p.degact[i] != 0.0 else 1.0
                rate = p.deg[i, q] * a * Ni * Qp / (p.Kdeg[i, q] + Qp)
                if p.convcons[i, q] != 0.0:
                    dy[nR + q] -= rate
                tq = int(p.convto[i, q])
                if tq >= 0:
                    dy[nR + tq] += p.convy[i, q] * rate


@njit(cache=True)
def comp_rhs(t, Y, U, MASK, p):
    nw = U.shape[0]
    ns = Y.shape[0] // nw
    dY = np.empty_like(Y)
    for w in range(nw):
        rhs_world(Y[w * ns:(w + 1) * ns], dY[w * ns:(w + 1) * ns], U[w], MASK[w], p)
    return dY


@njit(cache=True)
def clamp_rhs(t, y, u, mask, p, tg, E, cidx):
    """再生実験用：プール変数 cidx を外部入力 E(t)（tg 上の線形補間）に固定した 1 世界の右辺。"""
    yy = y.copy()
    nt = tg.shape[0]
    j = np.searchsorted(tg, t) - 1
    if j < 0:
        j = 0
    if j > nt - 2:
        j = nt - 2
    w = (t - tg[j]) / (tg[j + 1] - tg[j]) if nt > 1 else 0.0
    if w < 0.0:
        w = 0.0
    if w > 1.0:
        w = 1.0
    for c in range(cidx.shape[0]):
        yy[cidx[c]] = E[j, c] + w * (E[j + 1, c] - E[j, c]) if nt > 1 else E[0, c]
    dy = np.empty_like(y)
    rhs_world(yy, dy, u, mask, p)
    for c in range(cidx.shape[0]):
        dy[cidx[c]] = 0.0
    return dy


@njit(cache=True)
def observe_traj(traj, u, mask, i, p):
    """世界の軌道 (nt, ns) から員 i の観測量。戻り値: Qe(nt,nQ), mu(nt), death(nt)。"""
    nR = p.nRQn[0]
    nQ = p.nRQn[1]
    nt = traj.shape[0]
    Qe_all = np.empty((nt, nQ))
    mu = np.empty(nt)
    death = np.empty(nt)
    upt = np.empty(nR)
    Qe = np.empty(nQ)
    for it in range(nt):
        y = traj[it]
        _qeff(y[nR:nR + nQ], p, Qe)
        Qe_all[it] = Qe
        m, d, _ = _rates(i, y[:nR], Qe, y[nR + nQ:], u, mask, p, upt)
        mu[it] = m
        death[it] = d
    return Qe_all, mu, death


class Tier0Model:
    """protocols.Runner が使うインタフェースの Tier 0 実装。"""
    tier = 0

    def __init__(self, par: dict, names=None, chem_ref=None, seed=1e-3):
        self.pd = par
        self.par = freeze(par)
        self.nR, self.nQ, self.n = (int(x) for x in par["nRQn"])
        self.ns = self.nR + self.nQ + self.n
        self.names = names or [f"m{i}" for i in range(self.n)]
        self.seed = seed
        self.comp_rhs = comp_rhs
        self.clamp_rhs = clamp_rhs
        # 受け手 i が読む環境変数（C4 曝露の完全性の宣言）
        # 「読む」= 自分の状態がその濃度に依存する（増殖に使わない漏れ取り込みは矢印を作らない：v1 4.6 節）
        self.reads_R = (par["ess"] != 0) | ((par["cap"] != 0) & (par["Yp"] != 0))
        self.reads_Q = np.isfinite(par["KI"]) | (par["kd"] != 0)
        ia = int(par["acid"][0])
        # 化学種の絶対許容幅の基準（単独では存在しないので相対許容幅を持てない：A5）
        ref = np.where(np.isfinite(par["KI"]), par["KI"], np.inf)
        with np.errstate(divide="ignore"):
            ref = np.minimum(ref, np.where(par["kd"] > 0, par["k"] / np.where(par["kd"] > 0, par["kd"], 1), np.inf))
        self.chem_ref = ref if chem_ref is None else chem_ref
        self.acid_index = ia

    # ---- 状態操作
    def empty_world(self):
        y = np.zeros(self.ns)
        y[:self.nR] = self.par.Rin
        return y

    def seed_member(self, y, i):
        y[self.nR + self.nQ + i] = self.seed[i] if hasattr(self.seed, '__len__') else self.seed

    def density(self, y, i):
        return y[..., self.nR + self.nQ + i]

    def transplant(self, ydst, ysrc, i, scale=1.0):
        ydst[self.nR + self.nQ + i] = scale * ysrc[self.nR + self.nQ + i]

    def strip(self, y, keep):
        for j in range(self.n):
            if j not in keep:
                y[self.nR + self.nQ + j] = 0.0

    def pool_slice(self):
        return slice(0, self.nR + self.nQ)

    def env_index(self, i):
        """受け手 i が読むプール変数の世界内添字（C4 の宣言）。名前 -> 添字。"""
        d = {f"R{r}": r for r in range(self.nR) if self.reads_R[i, r]}
        d.update({f"Q{q}": self.nR + q for q in range(self.nQ) if self.reads_Q[i, q]})
        return d

    # ---- 観測量
    def observe(self, traj, u, mask, i):
        """階層 -> (名前リスト, 配列 (nt,nk))。env は i が読む資源、chem は i が読む化学種。"""
        traj = np.ascontiguousarray(traj)
        Qe, mu, death = observe_traj(traj, np.ascontiguousarray(u, dtype=float), np.ascontiguousarray(mask), i, self.par)
        rs = [r for r in range(self.nR) if self.reads_R[i, r]]
        qs = [q for q in range(self.nQ) if self.reads_Q[i, q]]
        out = {
            "env": ([f"R{r}" for r in rs], traj[:, rs]),
            "chem": ([f"Q{q}" for q in qs], Qe[:, qs]),
            "cell": (["mu"], mu[:, None]),
            "pop": (["N"], traj[:, [self.nR + self.nQ + i]]),
        }
        if self.pd["kd"][i].any() or self.pd["kappa"][i].any():
            out["cell"] = (["mu", "death"], np.stack([mu, death], axis=1))
        return out

    def tolerances(self, obs_ss, i, frac=0.1):
        """T-conv：同じ u_i の単独定常値の frac。化学種は基準濃度（KI など）の frac。"""
        tol = {}
        for lev, (names, arr) in obs_ss.items():
            v = np.abs(np.asarray(arr).reshape(-1))
            if lev == "chem":
                qs = [q for q in range(self.nQ) if self.reads_Q[i, q]]
                tol[lev] = frac * self.chem_ref[i, qs]
            elif lev == "cell" and len(names) == 2:
                tol[lev] = frac * np.array([v[0], self.par.k])   # 死亡率は希釈率を基準
            else:
                tol[lev] = frac * v
        return tol


# ---------------------------------------------------------------- PM1〜PM4 のモデル
V1_SENDER = dict(Xin=20.0, V=20.0, KX=1.0, Y=2.5e-4, m=2e-4)
MU0 = 0.01
K_DIL = 1 / 600.0


def _add_v1_sender(p, i, rX, eps_on=None, eps=0.0, grow_on_leak=True):
    """v1 型の送り手（私有基質 rX、活動は輸送体容量、漏れ eps で資源 eps_on も取る）。"""
    s = V1_SENDER
    p["Rin"][rX] = s["Xin"]
    p["cap"][i, rX] = s["V"]; p["Kp"][i, rX] = s["KX"]; p["Yp"][i, rX] = s["Y"]; p["prim"][i, rX] = 1
    p["capact"][i] = 1; p["maint"][i] = s["m"]
    if eps_on is not None and eps > 0:
        r, Kr = eps_on
        p["cap"][i, r] = eps * s["V"]; p["Kp"][i, r] = Kr
        p["Yp"][i, r] = s["Y"] if grow_on_leak else 0.0


def pm1(eps=0.002, n_senders=1, Sin=2.0, KB=0.05, YB=0.5, load=1.0, grow_on_leak=False):
    """PM1：共有栄養 1 つ、負荷つきの受け手 B（員 0）、v1 型の送り手 A（員 1..）。"""
    n = 1 + n_senders
    nR = 1 + n_senders
    p = make_par(n, nR, 0)
    p["Rin"][0] = Sin
    p["mu0"][0] = MU0; p["load"][0] = load; p["ess"][0, 0] = 1; p["K"][0, 0] = KB; p["c"][0, 0] = 1 / YB
    for j in range(n_senders):
        _add_v1_sender(p, 1 + j, 1 + j, eps_on=(0, KB), eps=eps, grow_on_leak=grow_on_leak)
    return Tier0Model(p, names=["B"] + [f"A{j + 1}" for j in range(n_senders)])


def pm2(Nin=0.66, liebig=True, KC=0.05, KN=0.01, Cin=2.0, YC=0.5, YN=5.0, sigma=2.0):
    """PM2：鏡像ツイン。私有炭素 C_0, C_1、共有窒素（資源 2）。"""
    p = make_par(2, 3, 0)
    p["Rin"][:] = [Cin, Cin, Nin]
    for i in range(2):
        p["mu0"][i] = MU0; p["load"][i] = 1.0; p["liebig"][i] = 1.0 if liebig else 0.0
        p["ess"][i, i] = 1; p["K"][i, i] = KC; p["c"][i, i] = 1 / YC
        p["ess"][i, 2] = 1; p["K"][i, 2] = KN; p["c"][i, 2] = 1 / YN; p["sig"][i, 2] = sigma
    return Tier0Model(p, names=["B", "A"])


def pm3_relay(KI=0.1, KW=1.0, vc=0.081, Sin=2.0, KB=0.05, YB=0.5):
    """リレー：A（員 1）の産物 W（Q0）を C（員 2）が阻害物質 Tx（Q1）に変える。受け手 B は員 0。"""
    p = make_par(3, 3, 2)
    p["Rin"][0] = Sin
    p["mu0"][0] = MU0; p["ess"][0, 0] = 1; p["K"][0, 0] = KB; p["c"][0, 0] = 1 / YB; p["KI"][0, 1] = KI
    _add_v1_sender(p, 1, 1); p["prodq"][1, 0] = 1.0
    _add_v1_sender(p, 2, 2)
    p["deg"][2, 0] = vc; p["Kdeg"][2, 0] = KW; p["convto"][2, 0] = 1; p["convy"][2, 0] = 1.0; p["convcons"][2, 0] = 0
    p["capact"][2] = 0   # C の活動は変換速度に掛かる（輸送体容量には掛けない）
    return Tier0Model(p, names=["B", "A", "C"])


def pm3_detox(KI=0.1, yT=0.0103, vd=0.457, Kd=0.01, Sin=2.0, KB=0.05, YB=0.5):
    """解毒：A（員 1）が阻害物質 Tx（Q0）を出し、C（員 2）が分解する。受け手 B は員 0。"""
    p = make_par(3, 3, 1)
    p["Rin"][0] = Sin
    p["mu0"][0] = MU0; p["ess"][0, 0] = 1; p["K"][0, 0] = KB; p["c"][0, 0] = 1 / YB; p["KI"][0, 0] = KI
    _add_v1_sender(p, 1, 1); p["prodq"][1, 0] = yT
    _add_v1_sender(p, 2, 2); p["deg"][2, 0] = vd; p["Kdeg"][2, 0] = Kd; p["capact"][2] = 0
    return Tier0Model(p, names=["B", "A", "C"])


def pm4(mech, eps=0.01, KI=0.1, yT=0.0103, kill=0.3, feed=0.0, Sin=2.0, KB=0.05, YB=0.5):
    """PM4：機構別の 2 体モデル。mech in {XENO, COMP, INHIB, KILL, FEED}。"""
    p = make_par(2, 2, 1)
    p["Rin"][0] = Sin
    p["mu0"][0] = MU0; p["load"][0] = 1.0; p["ess"][0, 0] = 1; p["K"][0, 0] = KB; p["c"][0, 0] = 1 / YB
    if mech == "COMP":
        _add_v1_sender(p, 1, 1, eps_on=(0, KB), eps=eps, grow_on_leak=False)
    else:
        _add_v1_sender(p, 1, 1)
    if mech == "INHIB":
        p["KI"][0, 0] = KI; p["prodq"][1, 0] = yT
    if mech == "KILL":
        # kappa*N_A = kill*k（公称）となるよう、xeno の定常密度で規格化
        NA = xeno_density()
        p["kappa"][0, 1] = kill * K_DIL / NA
    if mech == "FEED":
        p["prodR"][1, 0] = feed
    return Tier0Model(p, names=["B", "A"])


def xeno_density():
    s = V1_SENDER
    qX = (K_DIL + s["m"]) / s["Y"]
    X = s["KX"] * qX / (s["V"] - qX)
    return K_DIL * (s["Xin"] - X) / qX
