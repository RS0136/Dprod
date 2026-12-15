"""Tier 3: v1 の SBML 受け手 4 つを、v1 式 (5) の送り手・ケモスタットと単一 ODE 系に組む。

SBML ファイル自体は編集せず、Antimony 文字列に rate rule を足して libRoadRunner (CVODE) で積分する。
密度は b = n_B / n_B*（単独密度に対する比）で持つ。c_dyn = 0 で媒体を固定した「モデル単独」になる。
"""
from __future__ import annotations
import os
import numpy as np
import antimony
import roadrunner

HERE = os.path.dirname(os.path.abspath(__file__))
SBML_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "data", "sbml"))

K_DIL = 1.0 / 600.0          # 0.1 h^-1
SENDER = dict(Xin=20.0, V=20.0, K=1.0, Y=2.5e-4, mA=2e-4, yW=1.0)
STEPS = (0.5, 2.0, 4.0, 8.0)
T_END, N_OUT = 6000.0, 601

SPECS = {
    "yeast": dict(
        file="BIOMD0000000172", nutrient="GLCo", J="HXT", nB_star=1e-3, grow_on_leak=1.0,
        pool=["GLCi", "G6P", "F6P", "F16bP", "DHAP", "GAP", "BPG", "P3G", "P2G", "PEP", "PYR", "AcAld"],
        atp="ATP", mol_s=["AcAld"], cpx_s=["PDC"], nmin=1e-6,
        load="ATPase_Katpase_14", load_note="ATPase の速度定数（ATP 需要）を u_B 倍する"),
    "ecoli": dict(
        file="BIOMD0000000217", nutrient="NH4", J="(vgdh + vgs)", nB_star=1e-4, grow_on_leak=1.0,
        pool=["GLN", "GLU", "AZGLU", "AZGLN"],
        atp="ATP", mol_s=["GLN"], cpx_s=["vgs", "AMP"], nmin=1e-6,
        load="Vglndem", load_note="グルタミン需要反応 vglndem の Vmax を u_B 倍する"),
    "lactis": dict(
        file="BIOMD0000000017", nutrient="halfglucose", J="R1", nB_star=1e-3, grow_on_leak=1.0,
        pool=["pyruvate", "AcCoA", "AcP", "AcO", "AcLac", "AcetoinIn"],
        atp="ATP", mol_s=["pyruvate"], cpx_s=["R2"], nmin=1e-6,
        load="R12_V_12", load_note="ATPase 反応 R12 の Vmax（ATP 需要）を u_B 倍する"),
    "cell": dict(
        file="MODEL1502270000", nutrient="s0", J="(et*vt*s0/(Kt + s0))", nB_star=None, grow_on_leak=0.0,
        pool=["si", "a"], atp=None, mol_s=[], cpx_s=["r_14"], nmin=None,
        load="wp", load_note="外来遺伝子 p の最大転写速度 wp（モデルに元からある負荷）を u_B とする"),
}

LAYERS = ["medium", "particle", "molecule_c", "molecule_s", "complex_c", "complex_s", "individual", "population"]


def _antimony_of(file_id):
    antimony.clearPreviousLoads()
    if antimony.loadSBMLFile(os.path.join(SBML_DIR, file_id + ".xml")) < 0:
        raise RuntimeError(antimony.getLastError())
    return antimony.getAntimonyString(antimony.getMainModuleName())


class Scenario:
    """一つの受け手 + v1 の送り手 + ケモスタット。"""

    def __init__(self, key):
        self.key = key
        self.sp = SPECS[key]
        ant = _antimony_of(self.sp["file"])
        S, J = self.sp["nutrient"], self.sp["J"]
        mu = "lam" if key == "cell" else "(c_k*c_J/c_Jstar)"
        KS = "c_KS"
        add = f"""
  c_J := {J};
  c_mu := {mu};
  c_qS := c_eps*c_u*c_V*{S}/({KS} + {S});
  c_qX := c_u*c_V*c_X/(c_K + c_X);
  {S}' = c_dyn*(c_k*(c_Sin - {S}) - c_nBs*c_b*c_J - c_nA*c_qS);
  c_b' = c_dyn*(c_mu - c_k)*c_b;
  c_X' = c_dyn*(c_k*(c_Xin - c_X) - c_nA*c_qX);
  c_nA' = c_dyn*(c_Y*(c_qX + c_w*c_qS) - c_mA - c_k)*c_nA;
  c_b = 1; c_X = 1; c_nA = 0; c_u = 1; c_eps = 0; c_dyn = 1; c_w = {self.sp['grow_on_leak']};
  c_k = {K_DIL!r}; c_Sin = 1; c_nBs = 1; c_Jstar = 1; c_KS = 1;
  c_V = {SENDER['V']}; c_K = {SENDER['K']}; c_Xin = {SENDER['Xin']}; c_Y = {SENDER['Y']}; c_mA = {SENDER['mA']};
end"""
        # 末尾の "end" の直前に挿入
        idx = ant.rfind("\nend")
        ant2 = ant[:idx] + add + ant[idx + 4:]
        if key == "cell":
            ant2 = ant2.replace("const cell, thetar, k_cm, s0,", "const cell, thetar, k_cm,")
        self.rr = roadrunner.RoadRunner()
        antimony.clearPreviousLoads()
        if antimony.loadAntimonyString(ant2) < 0:
            raise RuntimeError(antimony.getLastError())
        sb = antimony.getSBMLString(antimony.getMainModuleName())
        self.rr = roadrunner.RoadRunner(sb)
        integ = self.rr.integrator
        integ.relative_tolerance = 1e-11
        integ.absolute_tolerance = 1e-14
        integ.maximum_num_steps = 200000
        self.species = list(self.rr.model.getFloatingSpeciesIds())
        self.reactions = list(self.rr.model.getReactionIds())
        self.S = S
        self.extra = [S, "c_b", "c_X", "c_nA", "c_J", "c_mu"]
        self.sel = ["time"] + self.extra + self.species + self.reactions
        self.rr.selections = self.sel
        self.stoich = np.array(self.rr.getFullStoichiometryMatrix())
        self.stoich_rows = list(self.rr.getFullStoichiometryMatrix().rownames)
        self.load_base = float(self.rr[self.sp["load"]])
        self._calibrate()

    # ---------- 単独モデル（媒体固定） ----------
    def internal_ss(self, S, load=None, x0=None, t_relax=None):
        """媒体を S に固定したモデル単独の定常状態（内部種の dict, J, mu）。"""
        rr = self.rr
        rr.resetAll()
        rr["c_dyn"] = 0.0
        rr["c_Jstar"] = getattr(self, "J_star", 1.0)
        self._set_load(load)
        if x0 is not None:
            for s in self.species:
                rr[s] = x0[s]
        rr[self.S] = S
        t = t_relax or (4e6 if self.key == "cell" else 2e4)
        t0 = 0.0
        for _ in range(60):
            rr.simulate(t0, t0 + t, 2)
            t0 += t
            x1 = np.array([rr[s] for s in self.species])
            rr.simulate(t0, t0 + t, 2)
            t0 += t
            x2 = np.array([rr[s] for s in self.species])
            if np.max(np.abs(x2 - x1) / (np.abs(x2) + 1e-30)) < 1e-11:
                break
        x = {s: float(rr[s]) for s in self.species}
        return x, float(rr["c_J"]), float(rr["c_mu"])

    def _set_load(self, load):
        if load is None:
            load = 0.0 if self.key == "cell" else 1.0
        self.rr[self.sp["load"]] = load if self.key == "cell" else self.load_base * load

    def _calibrate(self):
        from scipy.optimize import brentq
        if self.key == "cell":
            f = lambda lS: self.internal_ss(np.exp(lS))[2] - K_DIL
            self.S_star = float(np.exp(brentq(f, np.log(5.0), np.log(500.0), xtol=1e-12, rtol=1e-13)))
            self.x_star, self.J_star, _ = self.internal_ss(self.S_star)
            self.Sin = 10.0 * self.S_star                 # 受け手は給餌の 0.9 を取る
            self.nB_star = K_DIL * (self.Sin - self.S_star) / self.J_star
            self.KS = self.S_star
            self.nmin_b = 1e-3
        else:
            self.S_star = float(self.rr[self.S])
            self.x_star, self.J_star, _ = self.internal_ss(self.S_star)
            self.nB_star = self.sp["nB_star"]
            self.Sin = self.S_star + self.nB_star * self.J_star / K_DIL
            self.KS = SENDER["K"]
            self.nmin_b = self.sp["nmin"] / self.nB_star
        xp, Jp, _ = self.internal_ss(1.01 * self.S_star, x0=self.x_star)
        xm, Jm, _ = self.internal_ss(0.99 * self.S_star, x0=self.x_star)
        self.R_J = float((np.log(Jp) - np.log(Jm)) / (np.log(1.01) - np.log(0.99)))
        self._xp, self._xm = xp, xm

    # ---------- 送り手の閉形式（補足 Note S3） ----------
    def sender_ss(self, u, eps, S=None):
        S = self.S_star if S is None else S
        w = self.sp["grow_on_leak"]
        qS = eps * u * SENDER["V"] * S / (self.KS + S)
        qX = (K_DIL + SENDER["mA"]) / SENDER["Y"] - w * qS
        if qX <= 0 or u * SENDER["V"] - qX <= 0:
            return None
        X = SENDER["K"] * qX / (u * SENDER["V"] - qX)
        nA = K_DIL * (SENDER["Xin"] - X) / qX
        if nA <= 0:
            return None
        return dict(qS=qS, qX=qX, X=X, nA=nA, phi=nA * qS)

    def eps_for_share(self, share):
        s = self.sender_ss(1.0, 1.0)      # w=0 なので qX, nA は eps に依らない
        return share * self.nB_star * self.J_star / s["phi"]

    # ---------- 実行 ----------
    def run(self, init, u=1.0, eps=0.0, load=None, T=T_END, n=N_OUT):
        """init: dict(S, b, X, nA, x=内部種 dict)。戻り値: dict(列名→配列), 失敗時刻（なければ None）。"""
        rr = self.rr
        rr.resetAll()
        rr["c_dyn"] = 1.0
        rr["c_Sin"], rr["c_nBs"], rr["c_Jstar"], rr["c_KS"] = self.Sin, self.nB_star, self.J_star, self.KS
        rr["c_u"], rr["c_eps"] = u, eps
        self._set_load(load)
        for s in self.species:
            rr[s] = init["x"][s]
        rr[self.S], rr["c_b"], rr["c_X"], rr["c_nA"] = init["S"], init["b"], init["X"], init["nA"]
        fail = None
        try:
            res = np.array(rr.simulate(0.0, T, n))
        except RuntimeError:
            # 解を失う実行（酵母: ATP が有限時間で 0）。保存時刻ごとに進め、失敗時刻を記録する
            rr.resetAll()
            rr["c_dyn"] = 1.0
            rr["c_Sin"], rr["c_nBs"], rr["c_Jstar"], rr["c_KS"] = self.Sin, self.nB_star, self.J_star, self.KS
            rr["c_u"], rr["c_eps"] = u, eps
            self._set_load(load)
            for s in self.species:
                rr[s] = init["x"][s]
            rr[self.S], rr["c_b"], rr["c_X"], rr["c_nA"] = init["S"], init["b"], init["X"], init["nA"]
            ts = np.linspace(0.0, T, n)
            rows = [np.array([rr[c] if c != "time" else 0.0 for c in self.sel])]
            for i in range(1, n):
                try:
                    r = np.array(rr.simulate(ts[i - 1], ts[i], 2))
                    rows.append(r[-1])
                except RuntimeError:
                    fail = float(ts[i])
                    break
            res = np.full((n, len(self.sel)), np.nan)
            res[: len(rows)] = np.array(rows)
            res[:, 0] = ts
        out = {c: res[:, i] for i, c in enumerate(self.sel)}
        return out, fail

    def state_at_end(self, out):
        return dict(S=out[self.S][-1], b=out["c_b"][-1], X=out["c_X"][-1], nA=out["c_nA"][-1],
                    x={s: out[s][-1] for s in self.species})

    # ---------- 保護量（v1 表 3） ----------
    def observables(self, out):
        o = {}
        o["medium"] = out[self.S]
        if self.key == "cell":
            o["particle"] = out["r_2"]                       # エネルギー生成 ns*nucat
        else:
            row = self.stoich[self.stoich_rows.index(self.sp["atp"])]
            atp = np.zeros_like(out["time"])
            for j, r in enumerate(self.reactions):
                if row[j] != 0:
                    atp = atp + np.maximum(0.0, row[j] * out[r])
            o["particle"] = atp
        o["molecule_c"] = sum(out[s] for s in self.sp["pool"])
        for s in self.sp["mol_s"]:
            o["molecule_s:" + s] = out[s]
        o["complex_c"] = out["c_J"]
        for s in self.sp["cpx_s"]:
            o["complex_s:" + s] = out[s]
        o["individual"] = out["c_mu"]
        o["population"] = out["c_b"]
        return o


def layer_of(name):
    return name.split(":")[0]


def loss_index(sc, out, fail_time, mu_min=0.5 * K_DIL):
    """v1 の喪失: 成長率 < 半分、密度 < n_min、または解の喪失。最初の保存時刻の index（なければ None）。"""
    t = out["time"]
    bad = (out["c_mu"] < mu_min) | (out["c_b"] < sc.nmin_b) | ~np.isfinite(out["c_mu"])
    if fail_time is not None:
        bad = bad | (t >= fail_time)
    idx = np.where(bad)[0]
    return int(idx[0]) if len(idx) else None
