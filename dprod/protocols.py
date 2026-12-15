"""初期化プロトコル I / II / III と、単独基準・結合系の同時積分（定義 v2.1）。

モデルは次のインタフェースを持つ（Tier0Model, HostAwareModel）:
  n, ns, par, comp_rhs(t, Y, U, MASK, par), empty_world(), seed_member(y,i), density(y,i),
  transplant(ydst, ysrc, i, scale), strip(y, keep), observe(traj,u,mask,i), tolerances(obs_ss,i)
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import odeint, solve_ivp

from . import measure as ms

LEVEL_ORDER = ("env", "chem", "info", "met", "reg", "cell", "pop")
PHYS = ("info", "met", "reg", "cell", "pop")


class Runner:
    def __init__(self, model, T=6000.0, nt=601, rtol=1e-10, atol=1e-13, tau=600.0, method="odeint",
                 breakdown_frac=0.01, tol_frac=0.1, max_chunks=60, const_alone=False):
        self.m = model
        self.T, self.nt = T, nt
        self.t = np.linspace(0.0, T, nt)
        self.rtol, self.atol, self.tau = rtol, atol, tau
        self.method = method
        self.bfrac = breakdown_frac
        self.tol_frac = tol_frac
        self._ss = {}
        self._eq = {}
        self._tol = {}
        self.nruns = 0
        self.max_chunks = max_chunks
        # const_alone：単独基準を積分せず単独定常の定数で置く。活動が本人の状態を変えない場合のみ妥当（E4b）。
        self.const_alone = const_alone

    # ------------------------------------------------------------ 積分
    def integrate(self, Y0, U, MASK, t):
        """Y0: (nw, ns)。戻り値 (nt, nw, ns)。"""
        m = self.m
        nw = Y0.shape[0]
        U = np.ascontiguousarray(U, dtype=float).reshape(nw, m.n)
        MASK = np.ascontiguousarray(MASK, dtype=np.int64).reshape(nw, m.n)
        y0 = np.ascontiguousarray(Y0, dtype=float).ravel()
        self.nruns += 1
        if self.method == "odeint":
            sol = odeint(m.comp_rhs, y0, t, args=(U, MASK, m.par), tfirst=True, rtol=self.rtol,
                         atol=self.atol, mxstep=200000)
        else:
            r = solve_ivp(m.comp_rhs, (t[0], t[-1]), y0, t_eval=t, args=(U, MASK, m.par),
                          method=self.method, rtol=self.rtol, atol=self.atol)
            sol = r.y.T
        return sol.reshape(len(t), nw, m.ns)

    def _relax(self, y, u, mask, max_chunks=None, chunk=50.0, tol=1e-7):
        max_chunks = max_chunks or self.max_chunks
        """1 世界を定常（omega 極限）まで緩和。戻り値 (y, converged, rate)。"""
        m = self.m
        U = np.asarray(u, float)[None, :]
        MASK = np.asarray(mask, np.int64)[None, :]
        t = np.array([0.0, chunk * self.tau])
        rate = np.inf
        for c in range(max_chunks):
            y1 = self.integrate(y[None, :], U, MASK, t)[-1, 0]
            # 収束判定：1 チャンク（50 滞留時間）での相対変化。速いモードの積分誤差に鈍感。
            scale = np.abs(y1) + 1e-9 * (np.abs(y1).max() + 1e-300)
            rate = float(np.max(np.abs(y1 - y) / scale))
            y = y1
            if rate < tol:
                return y, True, rate
        return y, False, rate

    def alone_ss(self, i, ui):
        """員 i の単独定常状態（供給一致：単独容器にも同じ流入培地）。"""
        key = (i, round(float(ui), 12))
        if key not in self._ss:
            m = self.m
            y = m.empty_world()
            m.seed_member(y, i)
            u = np.zeros(m.n); u[i] = ui
            mask = np.zeros(m.n, np.int64); mask[i] = 1
            y, ok, rate = self._relax(y, u, mask)
            self._ss[key] = (y, ok)
        return self._ss[key][0].copy()

    def alone_ok(self, i, ui, floor=1e-9):
        """C1/C2：単独で生存し定常に収束するか。"""
        self.alone_ss(i, ui)
        y, ok = self._ss[(i, round(float(ui), 12))]
        return bool(ok and self.m.density(y, i) > floor)

    def invasion_init(self, i, C, u, alpha=1.0):
        """プロトコル II の初期状態：受け手 i と共有プールは単独定常、相手は細胞だけを加える。"""
        m = self.m
        y = self.alone_ss(i, u[i])
        for j in C:
            a = alpha[j] if isinstance(alpha, dict) else alpha
            m.transplant(y, self.alone_ss(j, u[j]), j, a)
        return y

    def coupled_eq(self, members, u, with_alone=False):
        """結合系の平衡 := プロトコル II（alpha=1）の omega 極限（F1）。

        単独世界も同じ積分で一緒に緩和し（同時積分）、プロトコル I の単独基準の初期状態に使う。
        こうすると構造的ゼロがプロトコル I でもビット単位で 0 になる。"""
        members = tuple(sorted(members))
        key = (members, tuple(round(float(x), 12) for x in np.asarray(u)[list(members)]))
        if key not in self._eq:
            m = self.m
            nw = 1 if self.const_alone else 1 + len(members)
            Y = np.zeros((nw, m.ns)); U = np.zeros((nw, m.n)); MASK = np.zeros((nw, m.n), np.int64)
            Y[0] = self.invasion_init(members[0], members[1:], u, 1.0)
            MASK[0, list(members)] = 1
            U[0, list(members)] = np.asarray(u, float)[list(members)]
            if not self.const_alone:
                for w, i in enumerate(members, start=1):
                    Y[w] = self.alone_ss(i, u[i]); U[w, i] = u[i]; MASK[w, i] = 1
            t = np.array([0.0, 50.0 * self.tau])
            ok = False
            rate = np.inf
            for c in range(self.max_chunks):
                Y1 = self.integrate(Y, U, MASK, t)[-1]
                scale = np.abs(Y1[0]) + 1e-9 * (np.abs(Y1[0]).max() + 1e-300)
                rate = float(np.max(np.abs(Y1[0] - Y[0]) / scale))
                Y = Y1
                if rate < 1e-7:
                    ok = True
                    break
            self._eq[key] = (Y[0], ok, rate, {i: Y[w] for w, i in enumerate(members, start=1)} if not self.const_alone else {})
        y, ok, rate, alone = self._eq[key]
        if with_alone:
            return y.copy(), ok, alone
        return y.copy(), ok

    # ------------------------------------------------------------ 許容幅
    def tol(self, i, ui):
        key = (i, round(float(ui), 12))
        if key not in self._tol:
            m = self.m
            y = self.alone_ss(i, ui)
            u = np.zeros(m.n); u[i] = ui
            mask = np.zeros(m.n, np.int64); mask[i] = 1
            obs = m.observe(y[None, :], u, mask, i)
            self._tol[key] = (m.tolerances(obs, i, self.tol_frac), {k: v[1][0].copy() for k, v in obs.items()})
        return self._tol[key]

    # ------------------------------------------------------------ スコア
    def score(self, i, traj_c, u_c, mask_c, traj_a, ui, t=None, tol=None, keep=False):
        """受け手 i の階層別スコア。breakdown なら d=inf と破綻前プロファイル pre。"""
        m = self.m
        t = self.t if t is None else t
        ua = np.zeros(m.n); ua[i] = ui
        ma = np.zeros(m.n, np.int64); ma[i] = 1
        oc = m.observe(traj_c, np.asarray(u_c, float), np.asarray(mask_c, np.int64), i)
        oa = m.observe(traj_a, ua, ma, i)
        tols, ss = self.tol(i, ui)
        if tol is not None:
            tols = tol
        tau_b = ms.breakdown_time(m.density(traj_c, i), m.density(traj_a, i), t, self.bfrac)
        out = dict(tau=tau_b, levels={})
        for lev in oc:
            names, yc = oc[lev]
            ya = oa[lev][1]
            if yc.shape[1] == 0:
                continue
            z = (yc - ya) / tols[lev]
            d, pre = ms.pointwise_score(z, t, tau_b)
            az = np.abs(z)
            kk = int(np.argmax(az.max(axis=0)))
            rec = dict(d=d, pre=pre, zT=z[-1].copy(), names=names, kmax=names[kk],
                       tmax=float(t[int(np.argmax(az[:, kk]))]),
                       zext=z[np.argmax(az, axis=0), np.arange(z.shape[1])].copy(),
                       fp={th: ms.first_passage(z, t, th) for th in (0.1, 0.5, 1.0)},
                       raw=np.abs(yc - ya).max(axis=0), ss=ss[lev])
            if keep:
                rec["z"] = z
            out["levels"][lev] = rec
        fin = [v["d"] for k, v in out["levels"].items()]
        out["D"] = max(fin) if fin else 0.0
        out["D_phys"] = max([v["d"] for k, v in out["levels"].items() if k in PHYS], default=0.0)
        out["D_env"] = max([v["d"] for k, v in out["levels"].items() if k in ("env", "chem")], default=0.0)
        return out

    # ------------------------------------------------------------ プロトコル
    def run_I(self, members, u, u0, receivers=None, keep=False, t=None):
        """steady_step：結合平衡（u0）から u へ。単独基準は単独定常（u0_i）から u_i へ。全方向を 1 回で。"""
        m = self.m
        members = tuple(sorted(members))
        receivers = members if receivers is None else receivers
        t = self.t if t is None else t
        yeq, ok, alone0 = self.coupled_eq(members, u0, with_alone=True)
        nw = 1 if self.const_alone else 1 + len(receivers)
        Y0 = np.zeros((nw, m.ns)); U = np.zeros((nw, m.n)); MASK = np.zeros((nw, m.n), np.int64)
        Y0[0] = yeq; U[0, list(members)] = np.asarray(u, float)[list(members)]; MASK[0, list(members)] = 1
        if not self.const_alone:
            for w, i in enumerate(receivers, start=1):
                Y0[w] = alone0[i]; U[w, i] = u[i]; MASK[w, i] = 1
        traj = self.integrate(Y0, U, MASK, t)
        res = {}
        for w, i in enumerate(receivers, start=1):
            ta = np.broadcast_to(self.alone_ss(i, u[i]), (len(t), m.ns)) if self.const_alone else traj[:, w]
            r = self.score(i, traj[:, 0], U[0], MASK[0], ta, u[i], t=t, keep=keep)
            r["eq_converged"] = ok
            res[i] = r
        if keep:
            res["traj"] = traj; res["U"] = U; res["MASK"] = MASK
        return res

    def run_II(self, i, C, u, alpha=1.0, keep=False, t=None):
        """invasion：受け手 i は単独定常 y*(u_i)、相手 C は alpha N_j*(u_j) の細胞だけ。"""
        m = self.m
        t = self.t if t is None else t
        nw = 1 if self.const_alone else 2
        Y0 = np.zeros((nw, m.ns)); U = np.zeros((nw, m.n)); MASK = np.zeros((nw, m.n), np.int64)
        Y0[0] = self.invasion_init(i, C, u, alpha)
        idx = [i] + list(C)
        U[0, idx] = np.asarray(u, float)[idx]; MASK[0, idx] = 1
        if not self.const_alone:
            Y0[1] = self.alone_ss(i, u[i]); U[1, i] = u[i]; MASK[1, i] = 1
        traj = self.integrate(Y0, U, MASK, t)
        ta = np.broadcast_to(self.alone_ss(i, u[i]), (len(t), m.ns)) if self.const_alone else traj[:, 1]
        r = self.score(i, traj[:, 0], U[0], MASK[0], ta, u[i], t=t, keep=keep)
        if keep:
            r["traj"] = traj; r["U"] = U; r["MASK"] = MASK
        return r

    def run_III(self, i, C, u, keep=False, t=None, rec_thresh=1.0):
        """removal：結合平衡（u）から相手を除き、単独基準（単独定常）と比べる。"""
        m = self.m
        t = self.t if t is None else t
        members = tuple(sorted([i] + list(C)))
        yeq, ok = self.coupled_eq(members, u)
        Y0 = np.zeros((2, m.ns)); U = np.zeros((2, m.n)); MASK = np.zeros((2, m.n), np.int64)
        y = yeq.copy(); m.strip(y, {i})
        Y0[0] = y; U[0, i] = u[i]; MASK[0, i] = 1
        Y0[1] = self.alone_ss(i, u[i]); U[1, i] = u[i]; MASK[1, i] = 1
        extinct = m.density(yeq, i) < self.bfrac * m.density(Y0[1], i)
        traj = self.integrate(Y0, U, MASK, t)
        r = self.score(i, traj[:, 0], U[0], MASK[0], traj[:, 1], u[i], t=t, keep=True)
        zall = np.concatenate([np.abs(v["z"]) for v in r["levels"].values()], axis=1).max(axis=1)
        r["D_irr"] = float(zall[-1])
        above = np.nonzero(zall > rec_thresh)[0]
        r["t_recover"] = 0.0 if above.size == 0 else (np.inf if above[-1] == len(t) - 1 else float(t[above[-1] + 1]))
        r["extinct_at_eq"] = bool(extinct)
        r["eq_converged"] = ok
        if not keep:
            for v in r["levels"].values():
                v.pop("z", None)
        return r


    # ------------------------------------------------------------ 再生・チューブ・曝露較正
    def run_clamped(self, i, ui, cidx, tg, E, y0=None, t=None, keep=False, tol=None):
        """受け手 i 単独に、プール変数 cidx の軌道 E(tg) を外部入力として与える（R1/R2/チューブ）。

        戻り値は単独基準（同じ初期状態から外部入力なしで解いた単独軌道）に対するスコア。"""
        m = self.m
        t = self.t if t is None else t
        u = np.zeros(m.n); u[i] = ui
        mask = np.zeros(m.n, np.int64); mask[i] = 1
        y0 = self.alone_ss(i, ui) if y0 is None else y0
        cidx = np.ascontiguousarray(cidx, dtype=np.int64)
        tg = np.ascontiguousarray(tg, dtype=float)
        E = np.ascontiguousarray(E, dtype=float).reshape(len(tg), len(cidx))
        self.nruns += 1
        sol = odeint(m.clamp_rhs, y0, t, args=(u, mask, m.par, tg, E, cidx), tfirst=True, rtol=self.rtol,
                     atol=self.atol, mxstep=200000)
        # 固定した変数は、観測量の計算では与えた入力値で置き換える
        for c, ci in enumerate(cidx):
            sol[:, ci] = np.interp(t, tg, E[:, c])
        base = self.integrate(y0[None, :], u[None, :], mask[None, :], t)[:, 0]
        r = self.score(i, sol, u, mask, base, ui, t=t, keep=keep, tol=tol)
        r["traj"] = sol if keep else None
        return r

    def tcal(self, i, ui, name, levels=PHYS, cap=1.0, nit=18):
        """曝露較正許容幅（A5）：受け手単独で環境変数 name だけを一定量ずらし、生理階層が cap に達する変化量。

        資源は下げる方向、化学種は上げる方向。達しなければ inf。"""
        m = self.m
        idx = m.env_index(i)[name]
        y = self.alone_ss(i, ui)
        e0 = y[idx]
        down = e0 > 0 and not name.startswith(("Q", "I", "H", "X"))

        def dphys(delta):
            val = e0 - delta if down else e0 + delta
            r = self.run_clamped(i, ui, [idx], np.array([0.0, self.T]), np.array([[val], [val]]))
            return max([v["d"] for k, v in r["levels"].items() if k in levels], default=0.0)
        if down:
            hi = e0 * (1 - 1e-9)
            if dphys(hi) <= cap:
                return np.inf
            lo = 0.0
        else:
            lo, hi = 0.0, max(1e-6, float(self.tol(i, ui)[0].get("chem", np.array([1.0]))[0]))
            k = 0
            while dphys(hi) <= cap:
                lo = hi; hi *= 4; k += 1
                if k > 25:
                    return np.inf
        for _ in range(nit):
            mid = 0.5 * (lo + hi)
            if dphys(mid) <= cap:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # ------------------------------------------------------------ 格子
    def grid_2body(self, recv, send, uA, uB, u0, protocol="I", alpha=1.0):
        """(u_send, u_recv) 格子で受け手 recv の階層別スコア行列 s[iA,iB] を返す（直列）。"""
        m = self.m
        out = {}
        aux = dict(tau=np.full((len(uA), len(uB)), np.inf))
        for a, ua in enumerate(uA):
            for b, ub in enumerate(uB):
                u = np.zeros(m.n); u[send] = ua; u[recv] = ub
                if protocol == "I":
                    uu0 = np.zeros(m.n); uu0[send] = u0[0]; uu0[recv] = u0[1]
                    r = self.run_I((recv, send), u, uu0, receivers=(recv,))[recv]
                elif protocol == "II":
                    r = self.run_II(recv, (send,), u, alpha)
                else:
                    r = self.run_III(recv, (send,), u)
                aux["tau"][a, b] = r["tau"]
                for lev, v in r["levels"].items():
                    out.setdefault(lev, np.zeros((len(uA), len(uB))))[a, b] = v["d"]
                    out.setdefault("pre_" + lev, np.zeros((len(uA), len(uB))))[a, b] = v["pre"]
                    out.setdefault("zT_" + lev, np.zeros((len(uA), len(uB))))[a, b] = v["zT"][np.argmax(np.abs(v["zT"]))]
        return out, aux
