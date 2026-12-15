"""E2：成分×階層の行列、スコープ分離（曝露と干渉）、方向の非対称、供給様式。

(1) 鏡像ツイン（Tier 1）：供給比 5 水準 × 律速則 2 種、(2) 送り手機構 4 種、(3) 予算不等式による境界の予測
（Tier 0 と Tier 1）、(4) 供給様式 3 種（Tier 0）。"""
from __future__ import annotations

import numpy as np

from common import Timer, pmap, save
from dprod import closedform as cf
from dprod import measure as ms
from dprod.models import hostaware as ha
from dprod.models import tier0
from dprod.protocols import PHYS, Runner

NIN = (600.0, 520.0, 480.0, 455.0, 420.0)
UG = np.round(np.linspace(0.0, 0.6, 7), 10)
I0 = 2
U0 = np.array([0.2, 0.2])
RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)
LEVELS = ("env", "chem", "info", "met", "reg", "cell", "pop")


def model(Nin, liebig, mech):
    return ha.twin(Nin=Nin, liebig=liebig, mech=mech)


def row(Nin, liebig, mech, prot, a):
    R = Runner(model(Nin, liebig, mech), **RK)
    out = []
    for ub in UG:
        u = np.array([ub, UG[a]])
        if prot == "I":
            res = R.run_I((0, 1), u, U0)
            r, r1 = res[0], res[1]
        else:
            r = R.run_II(0, (1,), u); r1 = None
        rec = dict(tau=r["tau"], d={l: v["d"] for l, v in r["levels"].items()},
                   zT={l: float(v["zT"][np.argmax(np.abs(v["zT"]))]) for l, v in r["levels"].items()},
                   raw_env=dict(zip(r["levels"]["env"]["names"], r["levels"]["env"]["raw"])),
                   Dphys=r["D_phys"], Dphys_rev=None if r1 is None else r1["D_phys"])
        if "chem" in r["levels"]:
            rec["raw_chem"] = dict(zip(r["levels"]["chem"]["names"], r["levels"]["chem"]["raw"]))
        out.append(rec)
    return out


def tcal_job(Nin, liebig, mech, ub):
    R = Runner(model(Nin, liebig, mech), **RK)
    names = list(R.m.env_index(0).keys())
    return {nm: R.tcal(0, ub, nm, nit=14) for nm in names if nm != "C0"}


def matrix(G):
    """(4 成分) × (階層) の行列。"""
    out = {}
    for lev, s in G.items():
        f = ms.four_layer(s, I0, I0)
        out[lev] = {k: f[k] for k in ("M0", "MA", "MB", "MAB", "D_stat", "D_A", "D_B", "D_x")}
    return out


def analyse(cfg, rowsI, rowsII, tc):
    Nin, liebig, mech = cfg
    res = dict(Nin=Nin, rule="liebig" if liebig else "product", mech=mech or "COMP_N")
    for prot, rows in (("I", rowsI), ("II", rowsII)):
        levs = [l for l in LEVELS if l in rows[0][0]["d"]]
        G = {l: np.array([[rows[a][b]["d"][l] for b in range(len(UG))] for a in range(len(UG))]) for l in levs}
        G["phys"] = np.maximum.reduce([G[l] for l in PHYS])
        res[f"matrix_{prot}"] = matrix(G)
        # 曝露（T-conv と T-cal）と生理の象限
        envc = G["env"] if "chem" not in G else np.maximum(G["env"], G["chem"])
        cal = np.zeros_like(envc)
        for a in range(len(UG)):
            for b in range(len(UG)):
                vals = []
                raw = dict(rows[a][b]["raw_env"]); raw.update(rows[a][b].get("raw_chem", {}))   # 遊離酸 h は総量 H の較正と対応しないので除く
                for nm, dc in tc[b].items():
                    if nm in raw and np.isfinite(dc) and dc > 0:
                        vals.append(raw[nm] / dc)
                cal[a, b] = max(vals) if vals else 0.0
        q = lambda E, P: dict(env_ok_phys_ok=int(((E <= 1) & (P <= 1)).sum()), env_out_phys_ok=int(((E > 1) & (P <= 1)).sum()),
                              env_ok_phys_out=int(((E <= 1) & (P > 1)).sum()), env_out_phys_out=int(((E > 1) & (P > 1)).sum()))
        res[f"quadrants_{prot}"] = dict(Tconv=q(envc, G["phys"]), Tcal=q(cal, G["phys"]))
        res[f"Denv_cal_{prot}"] = cal
        res[f"Denv_conv_{prot}"] = envc
        res[f"Dphys_{prot}"] = G["phys"]
        res[f"zT_{prot}"] = {l: np.array([[rows[a][b]["zT"][l] for b in range(len(UG))] for a in range(len(UG))]) for l in levs}
    res["tcal"] = [{k: v for k, v in t.items()} for t in tc]
    # 方向の非対称（プロトコル I、対称ツインのみ）
    if mech is None:
        ab = np.array([[rowsI[a][b]["Dphys"] for b in range(len(UG))] for a in range(len(UG))])
        ba = np.array([[rowsI[a][b]["Dphys_rev"] for b in range(len(UG))] for a in range(len(UG))])
        n_ok = n_tot = 0
        for a in range(len(UG)):
            for b in range(len(UG)):
                if a != b and max(ab[a, b], ba[a, b]) > 1e-3 and np.isfinite(ab[a, b]) and np.isfinite(ba[a, b]):
                    n_tot += 1
                    n_ok += int(np.sign(np.log(ab[a, b] / ba[a, b])) == np.sign(UG[b] - UG[a]))
        res["asymmetry"] = dict(n=n_tot, n_sign_ok=n_ok, log_ratio=np.log(np.maximum(ab, 1e-300) / np.maximum(ba, 1e-300)))
    return res


# ---------------------------------------------------------------- (3) 予算境界
def boundary_tier1(Nin, ub, tol=2e-3):
    """u_A の切り替え境界：観測（プロトコル I 終端で生理階層が動くか）と予算の予測。"""
    R = Runner(model(Nin, True, None), **RK)
    k = R.m.par.k

    def alone(u):
        y = R.alone_ss(0, u)
        o = ha.observe_traj(y[None, :], np.array([u, 0.0]), 0, R.m.par)[0]
        dem = R.m.par.nn * (o[2] + R.m.par.sigN[0] * o[4]) * R.m.density(y, 0)
        E = 1 - o[8]
        return dem, R.m.par.KN * E / (1 - E)

    def margin(ua):
        dA, nA = alone(ua); dB, nB = alone(ub)
        return k * (Nin - max(nA, nB)) - dA - dB

    def switched(ua):
        u = np.array([ub, ua])
        r = R.run_I((0, 1), u, U0)
        return max(abs(r[i]["levels"]["met"]["zT"][0]) for i in (0, 1)) > 1e-4

    def bis(f, lo=0.0, hi=0.6):
        if f(lo):
            return 0.0
        if not f(hi):
            return np.inf
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if f(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
    obs = bis(switched)
    pred = bis(lambda ua: margin(ua) < 0)
    # 曝露較正許容幅での D_env（境界直下）
    return dict(Nin=Nin, uB=ub, observed=obs, predicted=pred)


def boundary_tier0(Nin, ub, tol=1e-5):
    R = Runner(tier0.pm2(Nin), nt=301)
    u0 = np.array([0.1, 0.1])

    def switched(ua):
        r = R.run_I((0, 1), np.array([ub, ua]), u0)
        return max(abs(r[i]["levels"]["pop"]["zT"][0]) for i in (0, 1)) > 1e-6

    def bis(f, lo=0.0, hi=0.5):
        if f(lo):
            return 0.0
        if not f(hi):
            return np.inf
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if f(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
    obs = bis(switched)
    pred = bis(lambda ua: cf.pm2_budget(ua, ub, Nin)[0] < 0)
    # 曝露較正：境界直下（観測境界の 0.999 倍）での D_env^cal
    dcal = None
    if np.isfinite(obs) and obs > 0:
        tc = R.tcal(0, ub, "R2", nit=24)
        r = R.run_I((0, 1), np.array([ub, obs]), u0)[0]
        raw = dict(zip(r["levels"]["env"]["names"], np.abs(r["levels"]["env"]["zT"]) * R.tol(0, ub)[0]["env"]))
        dcal = float(raw["R2"] / tc)
    return dict(Nin=Nin, uB=ub, observed=obs, predicted=pred, Denv_cal_at_boundary=dcal)


# ---------------------------------------------------------------- (4) 供給様式
def feed_modes(eps=0.01):
    """PM1 型の競合（Tier 0）を 3 つの供給様式で。定常（終端）の符号つき偏差と、どの階層が盲目か。"""
    out = {}
    uA = (0.5, 1.0, 2.0, 4.0, 8.0)
    NA = tier0.xeno_density()
    # ケモスタット
    m = tier0.pm1(eps); R = Runner(m, nt=601)
    u0 = np.array([0.2, 1.0])
    out["chemostat"] = {str(ua): {l: float(v["zT"][0]) for l, v in R.run_I((0, 1), np.array([0.2, ua]), u0)[0]["levels"].items()} for ua in uA}
    out["chemostat"]["M0"] = {l: float(v["d"]) for l, v in R.run_I((0, 1), u0, u0)[0]["levels"].items()}
    # タービドスタット（受け手の密度を一定に保つ）
    m0 = tier0.pm1(eps)
    Nset = R.m.density(R.alone_ss(0, 0.2), 0)
    pd = m0.pd; pd["acid"][4] = 1.0; pd["acid"][5] = 0.0
    mt = tier0.Tier0Model(pd, names=m0.names, seed=np.array([Nset, NA]))
    Rt = Runner(mt, nt=601)
    out["turbidostat"] = {str(ua): {l: float(v["zT"][0]) for l, v in Rt.run_I((0, 1), np.array([0.2, ua]), u0)[0]["levels"].items()} for ua in uA}
    out["turbidostat"]["M0"] = {l: float(v["d"]) for l, v in Rt.run_I((0, 1), u0, u0)[0]["levels"].items()}
    # 連続継代バッチ：流れなし、周期 tc ごとに 1/Dil に希釈（平均希釈率は同じ k）
    mb = tier0.pm1(eps); pdb = mb.pd; pdb["k"] = 0.0
    mb = tier0.Tier0Model(pdb, names=mb.names)
    Rb = Runner(mb, nt=601)
    tc, Dil = 600.0, np.e
    t = np.linspace(0, tc, 121)

    def cycle_ss(ua, ncyc=60):
        Y = np.zeros((2, mb.ns)); U = np.array([[0.2, ua], [0.2, 0.0]]); MASK = np.array([[1, 1], [1, 0]])
        for w in range(2):
            Y[w] = mb.empty_world()
        Y[:, 2] = 0.5; Y[0, 3] = NA
        feed = mb.empty_world()
        tr = None
        for c in range(ncyc):
            tr = Rb.integrate(Y, U, MASK, t)
            Y = tr[-1].copy()
            Y[:, :2] = Y[:, :2] / Dil + (1 - 1 / Dil) * feed[:2]
            Y[:, 2:] = Y[:, 2:] / Dil
        return tr, U, MASK
    res = {}
    for ua in uA:
        tr, U, MASK = cycle_ss(ua)
        oc = mb.observe(tr[:, 0], U[0], MASK[0], 0); oa = mb.observe(tr[:, 1], U[1], MASK[1], 0)
        mu_c, mu_a = oc["cell"][1][:, 0], oa["cell"][1][:, 0]
        res[str(ua)] = dict(
            mean_mu=float((np.trapezoid(mu_c, t) - np.trapezoid(mu_a, t)) / (0.1 * np.trapezoid(mu_a, t))),
            mu_sup=float(np.max(np.abs(mu_c - mu_a)) / (0.1 * np.trapezoid(mu_a, t) / tc)),
            N_end=float((tr[-1, 0, 2] - tr[-1, 1, 2]) / (0.1 * tr[-1, 1, 2])),
            S_sup=float(np.max(np.abs(tr[:, 0, 0] - tr[:, 1, 0])) / (0.1 * np.mean(tr[:, 1, 0]))))
    out["serial_batch"] = res
    return out


def main():
    tm = Timer()
    cfgs = [(Nin, lb, None) for Nin in NIN for lb in (True, False)] + \
           [(Nin, True, mech) for mech in ("INHIB", "ACID", "ANALOG", "KILL") for Nin in (600.0, 480.0)]
    jobs = [(c[0], c[1], c[2], prot, a) for c in cfgs for prot in ("I", "II") for a in range(len(UG))]
    rows = pmap(row, jobs, batch=1)
    print("grid runs done", tm(), flush=True)
    tcs = pmap(tcal_job, [(c[0], c[1], c[2], ub) for c in cfgs for ub in UG], batch=1)
    print("tcal done", tm(), flush=True)
    res = {"configs": []}
    k = 0
    for ci, c in enumerate(cfgs):
        rI = rows[k:k + len(UG)]; rII = rows[k + len(UG):k + 2 * len(UG)]; k += 2 * len(UG)
        tc = tcs[ci * len(UG):(ci + 1) * len(UG)]
        a = analyse(c, rI, rII, tc)
        res["configs"].append(a)
        print(a["Nin"], a["rule"], a["mech"], "I phys", {q: float('%.3g' % a["matrix_I"]["phys"][q]) for q in ("M0", "MA", "MB", "MAB")},
              "env", float('%.3g' % a["matrix_I"]["env"]["MAB"]), "quad", a["quadrants_I"], a.get("asymmetry", {}).get("n_sign_ok"), a.get("asymmetry", {}).get("n"), flush=True)
    b1 = pmap(boundary_tier1, [(Nin, ub) for Nin in (480.0, 455.0) for ub in (0.2, 0.4, 0.6)], batch=1)
    b0 = pmap(boundary_tier0, [(Nin, ub) for Nin in (0.66, 0.70, 0.74) for ub in (0.1, 0.3, 0.5)], batch=1)
    res["boundary_tier1"] = b1; res["boundary_tier0"] = b0
    print("boundary T1", [(b["Nin"], b["uB"], round(b["observed"], 4), round(b["predicted"], 4)) for b in b1], flush=True)
    print("boundary T0", [(b["Nin"], b["uB"], round(b["observed"], 5), round(b["predicted"], 5), b["Denv_cal_at_boundary"]) for b in b0], flush=True)
    res["feed_modes"] = feed_modes()
    print("feed modes", res["feed_modes"], flush=True)
    res["grid"] = dict(u=UG, nominal=U0)
    res["runtime_s"] = tm()
    save("E2", res)
    print("done", tm())


if __name__ == "__main__":
    main()
