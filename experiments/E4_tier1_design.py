"""E4a の Tier 1 版：host-aware 細胞 3 体（受け手 B、送り手 A、C）の設計例。
加法（同じ阻害物質を 2 体が分泌）、リレー（A が前駆体 W を分泌、C が W を阻害物質 I に変換）、解毒（A が I を分泌、C が分解）。
炭素は私有、窒素は過剰。連合関数 v(C) は活動の頂点（0.1, 0.2, 0.4）の最大、公称は 0.2。"""
import itertools

import numpy as np

from common import Timer, pmap, save
from dprod import measure as ms
from dprod.graph import structurally_zero
from dprod.models import hostaware as ha
from dprod.protocols import Runner

RK = dict(rtol=1e-8, atol=1e-11, max_chunks=12)
ULO, UNOM, UHI = 0.1, 0.2, 0.4
PAR = dict(additive=dict(y=0.05), relay=dict(conv=1.0), detox=dict(deg=30.0))     # 仮定値


def build(kind):
    p = ha.make_par(3); p["spill"][0] = 100.0; p["wpmax"][:] = 100.0; p["KI"][0] = 20.0
    if kind == "additive":
        p["ysec"][1, 0] = PAR[kind]["y"]; p["ysec"][2, 0] = PAR[kind]["y"]
    elif kind == "relay":
        p["ysec"][1, 3] = 1.0; p["convWI"][2] = PAR[kind]["conv"]
    elif kind == "detox":
        p["ysec"][1, 0] = 1.0; p["degI"][2] = PAR[kind]["deg"]
    return ha.HostAwareModel(p, names=["B", "A", "C"])


def job(kind, prot, C):
    m = build(kind); R = Runner(m, **RK)
    u0 = np.array([UNOM] * 3)
    best, bl, nom = 0.0, {}, None
    for vert in itertools.product(*[(ULO, UNOM, UHI)] * len(C)):
        u = u0.copy(); u[list(C)] = vert
        r = R.run_I(tuple([0] + list(C)), u, u0, receivers=(0,))[0] if prot == "I" else R.run_II(0, list(C), u)
        lev = {l: x["d"] for l, x in r["levels"].items()}
        if all(v == UNOM for v in vert):
            nom = lev
        for l, x in lev.items():
            bl[l] = max(bl.get(l, 0.0), x)
        best = max(best, r["D"])
    return dict(kind=kind, prot=prot, C="".join("BAC"[j] for j in C), v=best, by_level=bl, nominal=nom)


def main():
    tm = Timer()
    jobs = [(k, p, C) for k in PAR for p in ("I", "II") for C in ([1], [2], [1, 2])]
    rows = pmap(job, jobs, batch=1)
    out = dict(params=PAR, activity=dict(lo=ULO, nominal=UNOM, hi=UHI))
    for k in PAR:
        out[k] = {}
        for p in ("I", "II"):
            rr = {r["C"]: r for r in rows if r["kind"] == k and r["prot"] == p}
            v = {frozenset(): 0.0, frozenset([1]): rr["A"]["v"], frozenset([2]): rr["C"]["v"], frozenset([1, 2]): rr["AC"]["v"]}
            cs = ms.coalition_summary(v, [1, 2])
            out[k][p] = dict(v={c: rr[c]["v"] for c in rr}, by_level={c: rr[c]["by_level"] for c in rr}, nominal={c: rr[c]["nominal"] for c in rr},
                             her=cs["her"], gap=cs["gap"], shapley={"BAC"[j]: x for j, x in cs["shapley"].items()})
            print(k, p, {c: float('%.3g' % rr[c]["v"]) for c in rr}, "nominal", {c: float('%.3g' % max(rr[c]["nominal"].values())) for c in rr}, flush=True)
        try:
            m = build(k); u0 = [UNOM] * 3
            out[k]["structural_zero"] = {"A->B": structurally_zero(m, 0, [1], u0), "C->B": structurally_zero(m, 0, [2], u0), "AC->B": structurally_zero(m, 0, [1, 2], u0)}
        except Exception as e:
            out[k]["structural_zero"] = repr(e)
        print(k, out[k]["structural_zero"], flush=True)
    a = out["additive"]["I"]["nominal"]
    out["additive"]["chem_additivity_nominal_I"] = a["AC"]["chem"] / (a["A"]["chem"] + a["C"]["chem"])
    print("chem additivity", out["additive"]["chem_additivity_nominal_I"], tm())
    out["runtime_s"] = tm()
    save("design_examples_tier1", out, sub="E4")


if __name__ == "__main__":
    main()
