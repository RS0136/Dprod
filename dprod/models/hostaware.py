"""Tier 1：host-aware 細胞（Weiße ら 2015、BioModels MODEL1502270000 の式）を 2 体以上ケモスタットで結合。

宿主部分の式と値は SBML 登録どおり（cl=0 のクロラムフェニコール項は省略）。拡張 X1–X6 は
すべて「仮定」で、パラメータを既定値（0 / inf）にすれば着脱できる。

世界の状態 = [C(n) 私有炭素, Nsh 共有窒素, Q(5)=(I 阻害物質, H 酸, X アナログ, W 産物, Bs 塩基)]
            + 員ごと [n, dead, si, a, r, et, em, q, p, mt, mm, mq, mr, mp, ct, cm, cq, cr, cp]

X1 異種モジュール : w_p = u * wpmax。J_p = gamma * c_p（外来タンパク質の合成流束、aa/min）
X2 第 2 の資源   : gamma = gmax * min(a/(Kg+a), thN)（Liebig）または gmax * a/(Kg+a) * thN（積型）、
                   thN = Nsh/(KN+Nsh)。窒素消費 = nn * (ttrate + sigN * J_p)（細胞あたり）
X3 忠実度        : e = (cnc + x)/(a + cnc + x), x = kapx * X。phi = exp(-Leff (e - e0)) が vt, vm に掛かる
X4 ストレス指標   : Kg/(Kg+a)（観測量のみ）
X2b 散逸        : 窒素律速でエネルギー a が際限なく溜まらないよう、-spill0 * a^2/(spill1 + a) を加える（仮定。
                   炭素律速域では相対 1e-6 以下で、窒素が無関係な項なので領域的ゼロは保たれる）
X5 生存率        : 死亡率 m_i = sum_j kappa_ij n_j p_j。V = n/(n+dead)
X6 送り手モジュール: 分泌 y_q * J_p（I, H, X, W, Bs）、給餌 yfeed_ji * J_p（i の炭素へ）、
                   漏れ取り込み epsC_ji（i の炭素を j の輸送体が取る。増殖には使わない）、
                   解毒 degI * p、変換 convWI * p（W→I）
受け手の感受性    : gamma/(1 + I/KI)、vt/(1 + h/Kh)（h は緩衝後の遊離酸）
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

# ---- SBML 登録の値（MODEL1502270000）
thetar = 426.869333896869
gmax = 1260.0
thetax = 4.37973339483464
Kt = 1000.0
Mmass = 1.0e8
we = 4.13917218782445
Km = 1000.0
vm = 5800.0
nx = 300.0
Kq = 152219.040373749
Kp = 180.137803092828
vt = 726.0
wr = 929.967887456483
wq = 948.93498829479
nq = 4
nr = 7549.0
ns_eff = 0.5
dm = 0.1
kb = 1.0
ku = 1.0
Kgamma = gmax / Kp

NQ = 5
NC = 19   # 員ブロックの長さ
P1 = namedtuple("P1", ["k", "Cin", "Nin", "KN", "nn", "liebig", "fid", "cnc", "Leff", "e0", "buf",
                       "wpmax", "sigN", "catN", "strK", "str_min", "str_r", "ysec", "yfeed", "epsC", "kappa",
                       "KI", "Kh", "kapx", "degI", "Kd", "convWI", "KW", "spill", "n"])


def make_par(n=2, k=1 / 600.0, Cin=385.0, Nin=1.0e9, KN=1.0, nn=1.0, liebig=1.0, catN=0.0,
             strK=0.0, str_min=0.0, str_r=0.0):
    z = np.zeros
    return dict(k=float(k), Cin=np.full(n, float(Cin)), Nin=float(Nin), KN=float(KN), nn=float(nn),
                liebig=float(liebig), fid=0.0, cnc=0.01, Leff=10.0, e0=0.0, buf=np.array([0.0, 1e-3]),
                wpmax=np.full(n, 100.0), sigN=z(n), catN=float(catN),
                strK=float(strK), str_min=float(str_min), str_r=float(str_r),
                ysec=z((n, NQ)), yfeed=z((n, n)), epsC=z((n, n)),
                kappa=z((n, n)), KI=np.full(n, np.inf), Kh=np.full(n, np.inf), kapx=z(n),
                degI=z(n), Kd=1.0, convWI=z(n), KW=1.0, spill=np.array([0.0, 1.0e3]), n=int(n))


def freeze(d):
    return P1(**{f: (np.ascontiguousarray(d[f]) if isinstance(d[f], np.ndarray) else d[f]) for f in P1._fields})


@njit(cache=True)
def _free_acid(H, Bs, beta, Kb):
    net = H - Bs
    netp = net if net > 0.0 else 0.0
    b = net - beta - Kb
    return 0.5 * (b + np.sqrt(b * b + 4.0 * Kb * netp))


@njit(cache=True)
def _cell(c, Cext, thN, g_str, I, h, X, p, i, wp, out):
    """細胞 1 個の代数量。c: 細胞状態 17、out: [lam, gamma, ttrate, nuimp, Jp, e, phi, fr, stress]。"""
    si = c[0]; a = c[1]; r = c[2]; et = c[3]; em = c[4]; q = c[5]; pp = c[6]
    ct = c[12]; cm = c[13]; cq = c[14]; cr = c[15]; cp = c[16]
    ap = a if a > 0.0 else 0.0
    sa = ap / (Kgamma + ap)
    if p.liebig != 0.0:
        lim = sa if sa < thN else thN
    else:
        lim = sa * thN
    gam = gmax * lim / (1.0 + I / p.KI[i])
    x = p.kapx[i] * X
    e = (p.cnc + x) / (ap + p.cnc + x)
    phi = np.exp(-p.Leff * (e - p.e0)) if p.fid != 0.0 else 1.0
    ttrate = (cq + cr + cp + ct + cm) * gam
    Cp = Cext if Cext > 0.0 else 0.0
    nuimp = g_str * phi * et * vt * Cp / (Kt + Cp) / (1.0 + h / p.Kh[i])
    rib = nr * (r + cr + cp + ct + cm + cq)
    out[0] = ttrate / Mmass
    out[1] = gam
    out[2] = ttrate
    out[3] = nuimp
    out[4] = gam * cp
    out[5] = e
    out[6] = phi
    out[7] = rib / (rib + nx * (pp + q + et + em))
    out[8] = Kgamma / (Kgamma + ap)


@njit(cache=True)
def rhs_world(y, dy, u, mask, p):
    n = p.n
    npool = n + 1 + NQ
    Nsh = y[n]
    I = y[n + 1]; H = y[n + 2]; X = y[n + 3]; W = y[n + 4]; Bs = y[n + 5]
    Ip = I if I > 0.0 else 0.0
    Xp = X if X > 0.0 else 0.0
    Wp = W if W > 0.0 else 0.0
    h = _free_acid(H if H > 0.0 else 0.0, Bs if Bs > 0.0 else 0.0, p.buf[0], p.buf[1])
    Np = Nsh if Nsh > 0.0 else 0.0
    thN = Np / (p.KN + Np)
    g_str = (p.str_min + (1.0 - p.str_min) * Np / (p.strK + Np)) if p.strK > 0.0 else 1.0
    g_rib = g_str if (p.strK > 0.0 and p.str_r != 0.0) else 1.0
    k = p.k
    for j in range(n):
        dy[j] = k * (p.Cin[j] - y[j])
    dy[n] = k * (p.Nin - Nsh)
    for q in range(NQ):
        dy[n + 1 + q] = -k * y[n + 1 + q]
    o = np.empty(9)
    for i in range(n):
        b = npool + i * NC
        if mask[i] == 0:
            for s in range(NC):
                dy[b + s] = 0.0
            continue
        dens = y[b]
        c = y[b + 2:b + NC]
        wp = u[i] * p.wpmax[i]
        _cell(c, y[i], thN, g_str, Ip, h, Xp, p, i, wp, o)
        lam = o[0]; gam = o[1]; ttrate = o[2]; nuimp = o[3]; Jp = o[4]; phi = o[6]
        si = c[0]; a = c[1]; r = c[2]; et = c[3]; em = c[4]; q = c[5]; pp = c[6]
        mt = c[7]; mm = c[8]; mq = c[9]; mr = c[10]; mp = c[11]
        ct = c[12]; cm = c[13]; cq = c[14]; cr = c[15]; cp = c[16]
        sip = si if si > 0.0 else 0.0
        ap = a if a > 0.0 else 0.0
        nucat = phi * em * vm * sip / (Km + sip)
        gx = gam / nx
        gr = gam / nr
        d = dy[b + 2:b + NC]
        d[0] = nuimp - nucat - lam * si
        d[1] = ns_eff * nucat - ttrate - lam * a
        if p.spill[0] != 0.0:
            d[1] -= p.spill[0] * ap * ap / (p.spill[1] + ap)   # X2b：余剰エネルギーの散逸（仮定）
        d[2] = (ku * (cr + ct + cm + cp + cq) + 2.0 * gr * cr + gx * (ct + cm + cp + cq)
                - kb * r * (mr + mt + mm + mp + mq) - lam * r)
        d[3] = gx * ct - lam * et
        d[4] = gx * cm - lam * em
        d[5] = gx * cq - lam * q
        d[6] = gx * cp - lam * pp
        tx = ap / (thetax + ap)
        d[7] = we * tx + ku * ct + gx * ct - kb * r * mt - dm * mt - lam * mt
        d[8] = we * tx + ku * cm + gx * cm - kb * r * mm - dm * mm - lam * mm
        d[9] = wq * tx / (1.0 + (q / Kq) ** nq) + ku * cq + gx * cq - kb * r * mq - dm * mq - lam * mq
        d[10] = g_rib * wr * ap / (thetar + ap) + ku * cr + gr * cr - kb * r * mr - dm * mr - lam * mr
        d[11] = wp * tx + ku * cp + gx * cp - kb * r * mp - dm * mp - lam * mp
        d[12] = kb * r * mt - ku * ct - gx * ct - lam * ct
        d[13] = kb * r * mm - ku * cm - gx * cm - lam * cm
        d[14] = kb * r * mq - ku * cq - gx * cq - lam * cq
        d[15] = kb * r * mr - ku * cr - gr * cr - lam * cr
        d[16] = kb * r * mp - ku * cp - gx * cp - lam * cp
        death = 0.0
        for j in range(n):
            if mask[j] != 0 and p.kappa[i, j] != 0.0:
                death += p.kappa[i, j] * y[npool + j * NC] * y[npool + j * NC + 2 + 6]
        dy[b] = (lam - k - death) * dens
        dy[b + 1] = death * dens - k * y[b + 1]
        # プールへの寄与
        dy[i] -= nuimp * dens
        n_extra = p.sigN[i] * (nx * k * pp if p.catN != 0.0 else Jp)
        dy[n] -= p.nn * (ttrate + n_extra) * dens
        for qq in range(NQ):
            if p.ysec[i, qq] != 0.0:
                dy[n + 1 + qq] += p.ysec[i, qq] * Jp * dens
        for j in range(n):
            if j == i:
                continue
            if p.yfeed[i, j] != 0.0:
                dy[j] += p.yfeed[i, j] * Jp * dens
            if p.epsC[i, j] != 0.0:
                Cj = y[j] if y[j] > 0.0 else 0.0
                dy[j] -= p.epsC[i, j] * u[i] * et * vt * Cj / (Kt + Cj) * dens
        if p.degI[i] != 0.0:
            dy[n + 1] -= p.degI[i] * pp * dens * Ip / (p.Kd + Ip)
        if p.convWI[i] != 0.0:
            rate = p.convWI[i] * pp * dens * Wp / (p.KW + Wp)
            dy[n + 1] += rate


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
def observe_traj(traj, u, i, p):
    n = p.n
    npool = n + 1 + NQ
    nt = traj.shape[0]
    out = np.empty((nt, 10))
    o = np.empty(9)
    b = npool + i * NC
    for it in range(nt):
        y = traj[it]
        Np = y[n] if y[n] > 0.0 else 0.0
        g_str = (p.str_min + (1.0 - p.str_min) * Np / (p.strK + Np)) if p.strK > 0.0 else 1.0
        h = _free_acid(y[n + 2] if y[n + 2] > 0 else 0.0, y[n + 5] if y[n + 5] > 0 else 0.0, p.buf[0], p.buf[1])
        _cell(y[b + 2:b + NC], y[i], Np / (p.KN + Np), g_str, y[n + 1] if y[n + 1] > 0 else 0.0, h,
              y[n + 3] if y[n + 3] > 0 else 0.0, p, i, u[i] * p.wpmax[i], o)
        out[it, :9] = o
        out[it, 9] = h
    return out


CELL0 = np.array([100.0, 1000.0, 10.0, 100.0, 100.0, 1000.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])


class HostAwareModel:
    tier = 1

    def __init__(self, par: dict, names=None, seed=1e-8, protect_p=False):
        self.pd = par
        self.par = freeze(par)
        self.n = int(par["n"])
        self.npool = self.n + 1 + NQ
        self.ns = self.npool + self.n * NC
        self.names = names or [f"m{i}" for i in range(self.n)]
        self.seed = seed
        self.comp_rhs = comp_rhs
        self.clamp_rhs = clamp_rhs
        self.protect_p = protect_p
        self.has_N = par["Nin"] < 1e8
        # 受け手が読む化学種（C4）
        self.reads_I = np.isfinite(par["KI"])
        self.reads_H = np.isfinite(par["Kh"])
        self.reads_X = par["kapx"] > 0
        self.has_death = par["kappa"].any(axis=1)

    def empty_world(self):
        y = np.zeros(self.ns)
        y[:self.n] = self.par.Cin
        y[self.n] = self.par.Nin
        return y

    def _b(self, i):
        return self.npool + i * NC

    def seed_member(self, y, i):
        b = self._b(i)
        y[b] = self.seed
        y[b + 2:b + NC] = CELL0

    def density(self, y, i):
        return y[..., self._b(i)]

    def transplant(self, ydst, ysrc, i, scale=1.0):
        b = self._b(i)
        ydst[b:b + NC] = ysrc[b:b + NC]
        ydst[b] = scale * ysrc[b]
        ydst[b + 1] = 0.0

    def strip(self, y, keep):
        for j in range(self.n):
            if j not in keep:
                b = self._b(j)
                y[b:b + NC] = 0.0

    def pool_slice(self):
        return slice(0, self.npool)

    def env_index(self, i):
        """受け手 i が読むプール変数の世界内添字（C4 の宣言）。名前 -> 添字。"""
        n = self.n
        d = {f"C{i}": i}
        if self.has_N:
            d["Nsh"] = n
        if self.reads_I[i]:
            d["I"] = n + 1
        if self.reads_H[i]:
            d["H"] = n + 2
        if self.reads_X[i]:
            d["X"] = n + 3
        return d

    def observe(self, traj, u, mask, i):
        traj = np.ascontiguousarray(traj)
        n = self.n
        o = observe_traj(traj, np.ascontiguousarray(u, dtype=float), i, self.par)
        b = self._b(i)
        cell = traj[:, b + 2:b + NC]
        env_names, env_cols = [f"C{i}"], [traj[:, i]]
        if self.has_N:
            env_names.append("Nsh"); env_cols.append(traj[:, n])
        chem_names, chem_cols = [], []
        if self.reads_I[i]:
            chem_names.append("I"); chem_cols.append(np.maximum(traj[:, n + 1], 0))
        if self.reads_H[i]:
            chem_names.append("h"); chem_cols.append(o[:, 9])
        if self.reads_X[i]:
            chem_names.append("X"); chem_cols.append(np.maximum(traj[:, n + 3], 0))
        cellnames, cellcols = ["lam"], [o[:, 0]]
        if self.has_death[i]:
            dens = traj[:, b]
            cellnames.append("V"); cellcols.append(dens / np.maximum(dens + traj[:, b + 1], 1e-300))
        if self.protect_p:
            cellnames.append("p"); cellcols.append(cell[:, 6])
        st = lambda cols: np.stack(cols, axis=1) if cols else np.zeros((traj.shape[0], 0))
        return {
            "env": (env_names, st(env_cols)),
            "chem": (chem_names, st(chem_cols)),
            "info": (["e", "phi"], o[:, [5, 6]]),
            "met": (["Echarge", "si"], np.stack([1.0 - o[:, 8], cell[:, 0]], axis=1)),
            "reg": (["r", "fr", "stress"], np.stack([cell[:, 2], o[:, 7], o[:, 8]], axis=1)),
            "cell": (cellnames, st(cellcols)),
            "pop": (["n"], traj[:, [b]]),
        }

    def tolerances(self, obs_ss, i, frac=0.1):
        tol = {}
        for lev, (names, arr) in obs_ss.items():
            v = np.abs(np.asarray(arr).reshape(-1))
            if lev == "chem":
                ref = []
                for nm in names:
                    if nm == "I":
                        ref.append(self.par.KI[i])
                    elif nm == "h":
                        ref.append(self.par.Kh[i])
                    else:
                        ref.append(self.par.cnc / self.par.kapx[i])
                tol[lev] = frac * np.array(ref)
            else:
                t = frac * v
                t = np.where(t > 0, t, np.inf)   # 単独で 0 の量（u=0 の p など）は相対許容幅を持てない
                tol[lev] = t
        return tol


# ---------------------------------------------------------------- 構成例
def single(k=1 / 600.0, Cin=385.0):
    """拡張なしの細胞 1 体（SBML 版との一致、v1 の回帰目標 S*=38.5 の確認用）。"""
    return HostAwareModel(make_par(1, k=k, Cin=Cin))


def twin(Nin=300.0, liebig=True, KN=2.0, sigN=3.0, wpmax=100.0, fid=False, catN=False,
         strK=0.0, str_min=0.0, str_r=False, spill0=100.0, mech=None, **kw):
    """鏡像ツイン：員 0 = 受け手 B（自然型）、員 1 = 送り手 A（鏡像型）。パラメータは同一。

    炭素は私有、窒素は共有。mech で送り手モジュール（X6）を 1 つ足す。対称ツインでは両者に同じモジュール。"""
    p = make_par(2, Nin=Nin, KN=KN, liebig=1.0 if liebig else 0.0, catN=1.0 if catN else 0.0,
                 strK=strK, str_min=str_min, str_r=1.0 if str_r else 0.0)
    p["spill"][0] = float(spill0)
    p["wpmax"][:] = wpmax
    p["sigN"][:] = sigN
    if fid:
        p["fid"] = 1.0
    add_mechanism(p, mech, **kw)
    return HostAwareModel(p, names=["B", "A"])


def add_mechanism(p, mech, send=1, recv=0, strength=1.0, **kw):
    """機構ライブラリ（4.3 節）。strength は無次元の倍率（1 で公称活動のとき D≈1 程度になるよう較正）。"""
    if mech is None or mech == "COMP" or mech == "XENO":
        return p
    if mech == "INHIB":
        p["ysec"][send, 0] = kw.get("y", 1.0) * strength; p["KI"][recv] = kw.get("KI", 20.0)
    elif mech == "ACID":
        p["ysec"][send, 1] = kw.get("y", 1.0) * strength; p["Kh"][recv] = kw.get("Kh", 20.0)
        p["buf"][0] = kw.get("beta", 25.0)
    elif mech == "ANALOG":
        p["ysec"][send, 2] = kw.get("y", 1.0) * strength; p["kapx"][recv] = kw.get("kapx", 5e-4)
        p["fid"] = 1.0
    elif mech == "KILL":
        p["kappa"][recv, send] = kw.get("kappa", 7.7e-3) * strength
    elif mech == "FEED":
        p["yfeed"][send, recv] = kw.get("y", 1.66) * strength
    elif mech == "LEAK":
        p["epsC"][send, recv] = kw.get("eps", 0.2) * strength
    else:
        raise ValueError(mech)
    return p
