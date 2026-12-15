"""E8 (optional): alone-referenced coalition deviation on public co-culture data.

Data: Piccardi, Vessman & Mitri 2019 PNAS 116:15979 (doi:10.1073/pnas.1906172116),
Dataset S2, sheet 'Figure 1A-D' (experiment of December 2018): CFU/ml of four species
(At, Ct, Ms, Oa) in metal-working fluid (MWF) batch cultures, in monoculture and in every
pair, trio and the quartet, three replicates, days 0,1,2,3,4,5,6,8,12.  CC BY 4.0.
The file is read as data only (python -I recommended); nothing in it is executed.

Measure (population level only; the data have no per-cell or pH series):
  y_i      = log10 AUC of CFU/ml over 12 days (trapezoid)          [primary]
           = log10 CFU/ml at each sampled day, sup over days        [secondary]
  alone    = monoculture of the same experiment (mean of replicates)
  delta_i  = null-calibrated from monoculture replicates: the largest pairwise replicate
             difference (with n=3 the empirical 95 % quantile of pairwise differences is the
             maximum), floored at 0.1 log10 (counting error).  Sensitivity: 2 x replicate SD.
  v_i(C)   = |mean_reps y_i(co-culture C+i) - mean_reps y_i(alone)| / delta_i
Run:  .venv/bin/python -I experiments/E8_public_data.py
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "E8", "piccardi2019", "pnas.1906172116.sd02.xlsx")
OUT = os.path.join(ROOT, "results", "E8")
SP = ["At", "Ct", "Ms", "Oa"]
CODES = {1: "At", 2: "Ct", 3: "Ms", 4: "Oa", 5: "At+Ct", 6: "At+Ms", 7: "At+Oa", 8: "Ct+Ms",
         9: "Ct+Oa", 10: "Ms+Oa", 11: "Ct+Ms+Oa", 12: "At+Ms+Oa", 13: "At+Ct+Oa",
         14: "At+Ct+Ms", 15: "At+Ct+Ms+Oa"}
FLOOR = 0.1  # log10 units


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def load():
    d = pd.read_excel(SRC, sheet_name="Figure 1A-D", header=None)
    rows = []
    for r in range(len(d)):
        if str(d.iat[r, 16]).strip() == "At 1" and isinstance(d.iat[r, 15], (int, float)):
            code = int(d.iat[r, 15])
            members = CODES[code].split("+")
            rr = r + 1
            while rr < len(d) and isinstance(d.iat[rr, 15], (int, float)) and not np.isnan(d.iat[rr, 15]):
                t = float(d.iat[rr, 15])
                for si, sp in enumerate(SP):
                    for rep in range(3):
                        v = d.iat[rr, 16 + 3 * si + rep]
                        if isinstance(v, (int, float)) and not np.isnan(v):
                            if sp not in members:
                                raise ValueError(f"value for absent species {sp} in code {code}")
                            rows.append((code, CODES[code], sp, rep + 1, t, float(v)))
                rr += 1
    df = pd.DataFrame(rows, columns=["code", "culture", "species", "rep", "day", "cfu"])
    return df


def auc_log(g):
    g = g.sort_values("day")
    if len(g) < 9:  # incomplete replicate series
        return np.nan
    return np.log10(np.trapezoid(g.cfu.values, g.day.values))


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    df.to_csv(os.path.join(OUT, "piccardi2019_fig1AD_long.csv"), index=False)
    n_cult = df.culture.nunique()
    assert n_cult == 15, n_cult

    # ---- observables per (culture, species, replicate)
    auc = (df.groupby(["culture", "species", "rep"])[["day", "cfu"]]
             .apply(auc_log).rename("y").reset_index().dropna())
    df["logcfu"] = np.log10(df.cfu.clip(lower=1.0))  # the file codes 'no colonies' as 1 CFU/ml

    def tol(vals, rule):
        vals = np.asarray(vals, float)
        if rule == "range":
            return max(FLOOR, float(vals.max() - vals.min()))
        return max(FLOOR, 2.0 * float(vals.std(ddof=1)))

    res = {}
    for rule in ("range", "2sd"):
        mono_mean, delta = {}, {}
        mono_t_mean, delta_t = {}, {}
        for sp in SP:
            m = auc[(auc.culture == sp) & (auc.species == sp)].y.values
            mono_mean[sp], delta[sp] = float(m.mean()), tol(m, rule)
            mt = df[(df.culture == sp) & (df.species == sp) & (df.day > 0)]
            piv = mt.pivot(index="day", columns="rep", values="logcfu")
            mono_t_mean[sp] = piv.mean(axis=1)
            # one tolerance per species for the time-resolved score: the largest of the per-day tolerances
            delta_t[sp] = max(tol(piv.loc[dd].dropna().values, rule) for dd in piv.index)

        # null check (C3): leave-one-out monoculture replicate against the mean of the others
        null = {}
        for sp in SP:
            m = auc[(auc.culture == sp) & (auc.species == sp)].y.values
            null[sp] = float(max(abs(m[i] - np.delete(m, i).mean()) for i in range(len(m))) / delta[sp])

        v, z, v_t = {}, {}, {}
        for cult in CODES.values():
            members = cult.split("+")
            if len(members) == 1:
                continue
            for sp in members:
                C = tuple(sorted(set(members) - {sp}))
                yc = auc[(auc.culture == cult) & (auc.species == sp)].y.values
                zz = (yc.mean() - mono_mean[sp]) / delta[sp]
                z[(sp, C)], v[(sp, C)] = float(zz), float(abs(zz))
                ct = df[(df.culture == cult) & (df.species == sp) & (df.day > 0)]
                cm = ct.groupby("day").logcfu.mean()
                v_t[(sp, C)] = float((cm - mono_t_mean[sp]).abs().max() / delta_t[sp])

        def analyse(vv):
            comms = [c for c in CODES.values() if c.count("+") >= 2]
            rows, per_rec = [], []
            for S in comms:
                mem = S.split("+")
                D_S, D_pairs, D_her = 0.0, 0.0, 0.0
                for i in mem:
                    others = tuple(sorted(set(mem) - {i}))
                    full = vv[(i, others)]
                    pair = {j: vv[(i, (j,))] for j in others}
                    sub = [vv[(i, tuple(sorted(c)))] for k in range(1, len(others) + 1)
                           for c in itertools.combinations(others, k)]
                    per_rec.append(dict(community=S, receiver=i, v_full=full,
                                        max_pair=max(pair.values()), sum_pair=sum(pair.values()),
                                        G=full - max(pair.values()), max_subset=max(sub),
                                        pairs=pair))
                    D_S = max(D_S, full)
                    D_pairs = max(D_pairs, max(pair.values()))
                    D_her = max(D_her, max(sub))
                rows.append(dict(community=S, N=len(mem), D_S=D_S, D_allpairs=D_pairs, D_her=D_her))
            # probabilities
            k1 = sum(r["D_S"] > 1 for r in rows if r["D_allpairs"] <= 1)
            n1 = sum(r["D_allpairs"] <= 1 for r in rows)
            k2 = sum(r["D_her"] > 1 for r in rows if r["D_S"] <= 1)
            n2 = sum(r["D_S"] <= 1 for r in rows)
            k3 = sum(p["v_full"] > 1 for p in per_rec if p["max_pair"] <= 1)
            n3 = sum(p["max_pair"] <= 1 for p in per_rec)
            k4 = sum(p["max_subset"] > 1 for p in per_rec if p["v_full"] <= 1)
            n4 = sum(p["v_full"] <= 1 for p in per_rec)
            k5 = sum(p["v_full"] <= 1 for p in per_rec if p["max_pair"] > 1)
            n5 = sum(p["max_pair"] > 1 for p in per_rec)
            return dict(
                communities=rows, receivers=per_rec,
                P_DS_gt1_given_allpairs_le1=dict(k=k1, n=n1, wilson95=wilson(k1, n1)),
                P_Dher_gt1_given_DS_le1=dict(k=k2, n=n2, wilson95=wilson(k2, n2)),
                receiver_level=dict(
                    P_vfull_gt1_given_pairs_le1=dict(k=k3, n=n3, wilson95=wilson(k3, n3)),
                    P_subset_gt1_given_vfull_le1=dict(k=k4, n=n4, wilson95=wilson(k4, n4)),
                    P_vfull_le1_given_some_pair_gt1=dict(k=k5, n=n5, wilson95=wilson(k5, n5))),
                G_median=float(np.median([p["G"] for p in per_rec])),
                G_range=[float(min(p["G"] for p in per_rec)), float(max(p["G"] for p in per_rec))],
                frac_G_positive=float(np.mean([p["G"] > 0 for p in per_rec])),
            )

        pairs_tbl = {f"{C[0]}->{sp}": dict(v=v[(sp, C)], z_signed=z[(sp, C)], v_timesup=v_t[(sp, C)])
                     for (sp, C) in v if len(C) == 1}
        res[rule] = dict(mono_log10AUC=mono_mean, delta_log10AUC=delta, delta_log10CFU_time=delta_t,
                         D_null_leave_one_out=null, pairs=pairs_tbl,
                         signed_z={f"{'+'.join(C)}->{sp}": z[(sp, C)] for (sp, C) in z},
                         auc=analyse(v), timesup=analyse(v_t))

    summary = dict(
        source=dict(paper="Piccardi, Vessman & Mitri 2019 PNAS 116:15979-15984",
                    doi="10.1073/pnas.1906172116", licence="CC BY 4.0",
                    file="Dataset S2 (pnas.1906172116.sd02.xlsx), sheet 'Figure 1A-D'",
                    retrieved_from="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6690002/supplementaryFiles",
                    retrieved="2026-12-13"),
        n_rows=int(len(df)), n_cultures=int(n_cult), days=sorted(df.day.unique().tolist()),
        missing=("co-culture At+Ct replicate 3 has only day 0 for both species (flagged 'strange replicate' "
                 "in the file); it is dropped from the AUC and from the daily means"),
        primary_rule="range", results=res)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res["range"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    # (a) signed deviation of each receiver in every coalition
    lab, val, col = [], [], []
    cmap = {1: "#4878a8", 2: "#e0a030", 3: "#a03030"}
    for sp in SP:
        ks = sorted([k for k in r["signed_z"] if k.endswith("->" + sp)], key=lambda s: (s.count("+"), s))
        for k in ks:
            lab.append(k.replace("->", "→")); val.append(r["signed_z"][k]); col.append(cmap[k.count("+") + 1])
    x = np.arange(len(lab))
    ax[0].bar(x, val, color=col)
    ax[0].axhline(1, ls=":", c="k", lw=0.8); ax[0].axhline(-1, ls=":", c="k", lw=0.8); ax[0].axhline(0, c="k", lw=0.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab, rotation=90, fontsize=6)
    ax[0].set_ylabel("signed deviation of log10 AUC (tolerances)")
    ax[0].set_title("(a) coalition → receiver; blue 1, orange 2, red 3 partners", fontsize=8)
    # (b) full coalition vs. best pair
    pr = r["auc"]["receivers"]
    for p in pr:
        ax[1].scatter(p["max_pair"], p["v_full"], c="#a03030" if p["community"].count("+") == 3 else "#e0a030", s=28)
        ax[1].annotate(p["receiver"], (p["max_pair"], p["v_full"]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    lim = [0.05, max(max(p["v_full"] for p in pr), max(p["max_pair"] for p in pr)) * 1.5]
    ax[1].plot(lim, lim, c="k", lw=0.5); ax[1].axhline(1, ls=":", c="k", lw=0.8); ax[1].axvline(1, ls=":", c="k", lw=0.8)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("largest pairwise v_i({j})"); ax[1].set_ylabel("v_i(S\\i)")
    ax[1].set_title("(b) whole coalition against the worst pair (orange trio, red quartet)", fontsize=8)
    # (c) sum of pairs vs full (additivity)
    for p in pr:
        ax[2].scatter(p["sum_pair"], p["v_full"], c="#a03030" if p["community"].count("+") == 3 else "#e0a030", s=28)
    lim2 = [0.05, max(max(p["sum_pair"] for p in pr), max(p["v_full"] for p in pr)) * 1.5]
    ax[2].plot(lim2, lim2, c="k", lw=0.5)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlim(lim2); ax[2].set_ylim(lim2)
    ax[2].set_xlabel("sum of pairwise v_i({j})"); ax[2].set_ylabel("v_i(S\\i)")
    ax[2].set_title("(c) whole coalition against the sum of pairs", fontsize=8)
    fig.suptitle("E8: Piccardi et al. 2019 (MWF, Dec 2018), population level, alone = monoculture", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "figS_E8.png"), dpi=160)
    fig.savefig(os.path.join(ROOT, "figures", "figS_E8.pdf"))

    # ---- console digest
    for rule in ("range", "2sd"):
        r = res[rule]
        print("==", rule, "delta", {k: round(x, 3) for k, x in r["delta_log10AUC"].items()},
              "null", {k: round(x, 2) for k, x in r["D_null_leave_one_out"].items()})
        for key in ("auc", "timesup"):
            a = r[key]
            print("  ", key, "P(D(S)>1|pairs<=1)", a["P_DS_gt1_given_allpairs_le1"],
                  "P(Dher>1|D(S)<=1)", a["P_Dher_gt1_given_DS_le1"])
            print("     receiver level", a["receiver_level"])
            print("     G median/range", round(a["G_median"], 2), [round(x, 2) for x in a["G_range"]],
                  "frac G>0", a["frac_G_positive"])
            for c in a["communities"]:
                print("     ", c)
    r = res["range"]
    print("pairs (range):")
    for k, x in r["pairs"].items():
        print("  ", k, {a: round(b, 2) for a, b in x.items()})
    print("receivers (range, auc):")
    for p in r["auc"]["receivers"]:
        print("  ", p["community"], p["receiver"], "full %.2f maxpair %.2f sum %.2f G %.2f maxsub %.2f" %
              (p["v_full"], p["max_pair"], p["sum_pair"], p["G"], p["max_subset"]))
    print("signed:", {k: round(x, 2) for k, x in r["signed_z"].items()})


if __name__ == "__main__":
    sys.exit(main())
