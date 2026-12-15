"""Generate publication-style vector-PDF figures from results/ summaries only.
Figures produced in paper/figures/:
  - fig3_product_map.pdf       (Main Fig 2: Tier 0 + temporally converged Tier 1 growth rate maps)
  - fig4_matrix_quadrants.pdf  (Main Fig 3: converged 13x13 matrix [conventional tol.] + calibrated quadrants + boundary)
  - fig6_multibody.pdf         (Main Fig 5: 2x2 Tier 0 multi-member communities, crisp publication typography)
  - fig6_distribution_main.pdf (Main Fig 6: Tier 2 distributional level & hysteretic memory core 3-panel figure)
  - fig8_protocols.pdf         (Main Fig 7: Tier 0 initialisation protocols, enlarged legends & math labels)
  - fig7_empirical.pdf         (Main Fig 8: Piccardi 2019 AA vs MWF C1 screening & AA coalitions, enlarged callouts)
  - fig2_bridge.pdf            (SI Fig S1: coupled-baseline vs monoculture reference comparison)
  - fig7_distribution.pdf      (SI Fig S2: full 6-panel Tier 2 structured & ABM diagnostics)
  - figS_E8.pdf                (SI Fig S3: Piccardi 2019 MWF C1-failure diagnostic)

Usage: PYTHONPATH=. .venv/bin/python experiments/make_biosystems_figures.py [2 3 5 6 7 8 S1 S2 S3]
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

from common import ROOT

INK, INK2, GRID = "#191919", "#555555", "#e4e4e4"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.labelsize": 10.5,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "figure.dpi": 150,
    "axes.grid": False,
    "lines.linewidth": 1.9,
    "axes.unicode_minus": False,
})

OUTDIR = os.path.join(ROOT, "paper", "figures")


def load(p):
    return json.load(open(os.path.join(ROOT, "results", p)))


def fl(x):
    return np.array([[np.inf if v == "inf" else (np.nan if v is None else v) for v in r] for r in x], float)


def savefig(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(os.path.join(OUTDIR, name + ".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUTDIR, name + ".png"), dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name, flush=True)


def heat(ax, x, y, s, title, xl, yl, vmax=None, logx=False, nominal=None, boxes=None, star=None):
    s = np.where(np.isfinite(s), s, np.nanmax(s[np.isfinite(s)]))
    vmax = vmax or max(2.0, float(np.nanmax(s)))
    im = ax.pcolormesh(x, y, s.T, cmap=SEQ, vmin=0, vmax=vmax, shading="nearest", rasterized=True)
    if np.nanmin(s) < 1 < np.nanmax(s):
        cs = ax.contour(x, y, s.T, levels=[1.0], colors=[INK], linewidths=1.6)
        ax.clabel(cs, fmt=r"$s=1$", fontsize=8.8, inline_spacing=3)
    if nominal is not None:
        dash_col = "#888888" if vmax is not None and np.nanmedian(s) < 0.15 * vmax else "white"
        ax.axvline(nominal[0], color=dash_col, lw=1.0, ls=(0, (4, 3)), alpha=0.85)
        ax.axhline(nominal[1], color=dash_col, lw=1.0, ls=(0, (4, 3)), alpha=0.85)
        ax.plot(*nominal, "o", ms=6.5, mfc="white", mec=INK, mew=1.3, zorder=5)
    for b in boxes or []:
        ax.add_patch(Rectangle((b["uA"][0], b["uB"][0]), b["uA"][1] - b["uA"][0], b["uB"][1] - b["uB"][0],
                               fill=False, ec=C[1], lw=1.4, zorder=4))
    if star is not None:
        ax.plot(*star, marker="*", ms=13, mfc=C[1], mec="white", mew=0.9, ls="none", zorder=6)
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_title(title, fontsize=10.2)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9.2)
    return im


# ------------------------------------------------------------------ Main Fig 2 (fig3_product_map)
def fig2():
    e0 = load("E1_tier0/summary.json")
    tw = load("R/twin_fine.json")
    uA, uB = np.array(e0["grid"]["uA"]), np.array(e0["grid"]["uB"])
    fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.6), constrained_layout=True)
    for j, (l, nm) in enumerate((("env", "resource"), ("cell", "cell"), ("pop", "population"))):
        x = e0["eps0.002_I"]["levels"][l]
        s = fl(x["s"]); a = x["argmax"]
        heat(axs[0, j], uA, uB, s,
             f"Tier 0 ($\\varepsilon=0.002$, I)  {nm}\n$M_{{AB}}={x['MAB']:.2f}$, $M_A={x['MA']:.2f}$, $M_B={x['MB']:.2f}$",
             r"sender activity $u_A$", r"receiver load $u_B$", logx=True,
             nominal=e0["grid"]["nominal"], boxes=x["pareto"], star=(uA[a[0]], uB[a[1]]))

    u = np.array(tw["grid"]["u"])
    panels = [
        ("Nin480_liebig_I", "cell:lam", r"Tier 1  $N_{\mathrm{in}}=480$, Liebig, I  growth rate", 1.3),
        ("Nin490_liebig_II", "cell:lam", r"Tier 1  $N_{\mathrm{in}}=490$, Liebig, II  growth rate", 3.3),
        ("Nin490_product_II", "cell:lam", r"Tier 1  $N_{\mathrm{in}}=490$, mult., II  growth rate", 3.3),
    ]
    z = lambda v: "0" if v < 1e-6 else (f"{v:.2g}" if v < 1 else f"{v:.2f}")
    for j, (key, ob, head, vm) in enumerate(panels):
        x = tw[key]; s = fl(x["grids"][ob]); f = x["obs"][ob]
        ia, ib = np.unravel_index(int(np.argmax(s)), s.shape)
        heat(axs[1, j], u, u, s,
             f"{head}\n$M_{{AB}}={f['MAB']:.2f}$, $M_A={z(f['MA'])}$, $M_B={z(f['MB'])}$",
             r"sender induction $u_A$", r"receiver induction $u_B$",
             nominal=tw["grid"]["nominal"], boxes=x["pareto"][ob], star=(u[ia], u[ib]), vmax=vm)
    savefig(fig, "fig3_product_map")


# ------------------------------------------------------------------ Main Fig 3 (fig4_matrix_quadrants: 2x2 with bounded scaling)
def fig3():
    bs = load("R/bounded_scaling.json")
    e2 = load("E2/summary.json")
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (a) Component x level matrix at Nin=480, Liebig, I: M0, MA, MB, MAB (abs. 0.10) vs MAB (rel. 10%)
    m_abs = bs["matrix_480"]["abs10"]
    m_rel = bs["matrix_480"]["rel10"]
    lev_map = [("env\n(conv.)", "env"), ("info*", "info"), ("met*", "met"),
               ("reg*", "reg_all"), ("cell", "cell"), ("pop", "pop")]
    M = np.array([[m_abs[k]["M0"], m_abs[k]["MA"], m_abs[k]["MB"], m_abs[k]["MAB"], m_rel[k]["MAB"]]
                  for _, k in lev_map], float)
    ax = axs[0, 0]
    im = ax.imshow(np.clip(M, 1e-3, 1e3), cmap=SEQ, norm=LogNorm(1e-3, 1e3), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = r"$<10^{-6}$" if v < 1e-6 else (f"{v:.2f}" if v < 10 else f"{v:.2g}")
            ax.text(j, i, txt, ha="center", va="center", color="white" if v > 3 else INK, fontsize=9.6,
                    fontweight="bold" if j == 3 and i in (1, 2, 3) else "normal")
    ax.axvline(3.5, color="white", lw=2.0)
    ax.set_xticks(range(5), [r"$M_0$", r"$M_A$", r"$M_B$", "$M_{AB}$\n(abs. 0.10)", "$M_{AB}$\n(rel. 10%)"], fontsize=9.6)
    ax.set_yticks(range(len(lev_map)), [l for l, _ in lev_map], fontsize=9.8)
    ax.set_title("(a) component $\\times$ level ($N_{\\mathrm{in}}=480$, Liebig, I)\n*info, met, reg linked via single variable $a$ ($x=0$)", fontsize=10.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = plt.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9.4)

    # (b) Environment vs physiology quadrants (Liebig, 5 feeds, abs. 0.10 bounded tolerance)
    ax = axs[0, 1]
    cfgs = sorted([c for c in bs["configs"] if c["rule"] == "liebig"], key=lambda c: -c["Nin"])
    quad = np.zeros((2, 2), int)
    for k, c in enumerate(cfgs):
        sc = c["by_scheme"]["abs10"]
        for pr, mk in (("I", "o"), ("II", "^")):
            E = fl(sc[f"Denv_{pr}"]).ravel(); P = fl(sc[f"Dphys_{pr}"]).ravel()
            ok = np.isfinite(E)
            Pp = np.where(np.isfinite(P), P, 1e3)
            ax.scatter(np.clip(E[ok], 0.35, 1.5), np.clip(Pp[ok], 1e-12, 1e3), s=34 if pr == "I" else 38, marker=mk,
                       color=C[k], alpha=0.88, lw=0.65, ec="#222222" if pr == "I" else "white",
                       label=f"$N_{{\\mathrm{{in}}}}={c['Nin']:.0f}$" if pr == "I" else None)
            for e_, p_ in zip(E[ok], Pp[ok]):
                quad[int(e_ > 1.0), int(p_ > 1.0)] += 1
    ax.axvline(1.0, color=INK2, lw=1.0); ax.axhline(1.0, color=INK2, lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.32, 1.55); ax.set_ylim(3e-13, 6e2)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.5])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=1000, numticks=7))
    for (ie, ip), (xx, yy, ha, va) in {(0, 0): (0.03, 0.03, "left", "bottom"), (1, 0): (0.97, 0.03, "right", "bottom"),
                                       (0, 1): (0.03, 0.97, "left", "top"), (1, 1): (0.97, 0.97, "right", "top")}.items():
        ax.text(xx, yy, f"$n={quad[ie, ip]}$", transform=ax.transAxes, ha=ha, va=va, fontsize=9.6, color=INK2)
    ax.set_xlabel(r"$D_{\mathrm{env}}$ (exposure-calibrated tol.)")
    ax.set_ylabel(r"$D_{\mathrm{phys}}$ (abs. 0.10 on bounded obs.)")
    ax.set_title("(b) environment vs physiology (Liebig; quadrants invariant across scalings)", fontsize=10.2)
    ax.legend(fontsize=9.0, loc="center left", frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="#dddddd", handletextpad=0.35, bbox_to_anchor=(0.01, 0.50))

    # (c) Switching boundary
    ax = axs[1, 0]
    ok_ = lambda b: isinstance(b["observed"], (int, float)) and isinstance(b["predicted"], (int, float)) and np.isfinite(b["observed"]) and np.isfinite(b["predicted"])
    b1 = [b for b in e2["boundary_tier1"] if ok_(b)]
    b0 = [b for b in e2["boundary_tier0"] if ok_(b)]
    ax.scatter([b["predicted"] for b in b0], [b["observed"] for b in b0], s=52, color=C[0], ec="white", lw=1, label="Tier 0", zorder=3)
    ax.scatter([b["predicted"] for b in b1], [b["observed"] for b in b1], s=52, color=C[1], ec="white", lw=1, marker="s", label="Tier 1", zorder=3)
    lim = [0, max([b["predicted"] for b in b0 + b1] + [b["observed"] for b in b0 + b1]) * 1.1]
    ax.plot(lim, lim, color=INK2, lw=1.1)
    ax.fill_between(lim, [0.9 * v for v in lim], [1.1 * v for v in lim], color=GRID, zorder=0)
    ax.set_xlabel(r"predicted switching boundary $u_A^{*}$")
    ax.set_ylabel("observed boundary")
    ax.set_title("(c) switching boundary (shaded band = $\\pm 10\\%$)", fontsize=10.2)
    ax.legend(loc="upper left", fontsize=9.4)

    # (d) Empirical resolution of H2c asymmetry reversal across bounded-observable tolerance schemes
    ax = axs[1, 1]
    tots = bs["totals"]
    sc_order = [("rel10", "rel. 10%\n(default)"), ("sym10", "sym. 10%\nmin($y^*,1-y^*$)"),
                ("logit10", "logit\n$\\delta=0.10$"), ("abs05", "abs.\n$\\delta=0.05$"),
                ("abs10", "abs.\n$\\delta=0.10$")]
    xs = np.arange(len(sc_order)); w = 0.28
    all_pct = [100.0 * tots[k]["D_phys"]["all"][0] / tots[k]["D_phys"]["all"][1] for k, _ in sc_order]
    lieb_pct = [100.0 * tots[k]["D_phys"]["liebig"][0] / tots[k]["D_phys"]["liebig"][1] for k, _ in sc_order]
    sa_pct = [100.0 * tots[k]["met:Echarge"]["all"][0] / tots[k]["met:Echarge"]["all"][1] for k, _ in sc_order]
    ax.bar(xs - w, all_pct, w * 0.88, color=C[0], label=r"$D_{\mathrm{phys}}$ (all 286 pairs)")
    ax.bar(xs, lieb_pct, w * 0.88, color=C[2], label=r"$D_{\mathrm{phys}}$ (Liebig, 76 pairs)")
    ax.bar(xs + w, sa_pct, w * 0.88, color=C[1], label=r"$s_a$ alone (286 pairs)")
    for i, (va, vl) in enumerate(zip(all_pct, lieb_pct)):
        ax.text(xs[i] - w - 0.03, va + 2.0, f"{va:.0f}%", ha="center", va="bottom", fontsize=7.8, color=C[0], fontweight="bold")
        ax.text(xs[i] + 0.03, vl + 2.0, f"{vl:.0f}%", ha="center", va="bottom", fontsize=7.8, color=C[2], fontweight="bold")
    ax.axhline(90, color=INK2, ls=":", lw=1.0)
    ax.set_xticks(xs, [lb for _, lb in sc_order], fontsize=9.0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("pairs with expected asymmetry sign (%)")
    ax.set_title("(d) load-asymmetry resolution across bounded scalings", fontsize=10.2)
    ax.legend(fontsize=8.6, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    savefig(fig, "fig4_matrix_quadrants")


# ------------------------------------------------------------------ Main Fig 5 (fig6_multibody: 2x2 crisp)
def fig5():
    de = load("E4/design_examples.json"); ns = load("E4/nstar.json")
    agg = {}
    for N in (2, 3, 4, 5, 6):
        p = os.path.join(ROOT, f"results/E4/communities_N{N}.json")
        if os.path.exists(p):
            agg[N] = json.load(open(p))["aggregate"]
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.2), constrained_layout=True)

    # (a) Designed examples
    ax = axs[0, 0]
    names = ["relay", "detox", "buffer", "neutralise"]
    lab = ["relay", "detox", "buffer", "neutralise"]
    w = 0.26
    for k, (cset, nm) in enumerate((("A", r"$\{A\}$"), ("C", r"$\{C\}$"), ("AC", r"$\{A,C\}$"))):
        v = [de[n]["I"]["v"][cset] if de[n]["I"]["v"][cset] > 1e-6 else np.nan for n in names]
        ax.bar(np.arange(4) + (k - 1) * w, v, w * 0.9, color=C[k], label=nm)
    ax.axhline(1, color=INK2, lw=0.9, ls="--")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 2.5e3)
    ax.set_xticks(range(4), lab)
    ax.set_ylabel(r"coalition value $v_B(C)$, protocol I")
    ax.legend(ncol=3, fontsize=9, loc="upper center")
    ax.set_title("(a) designed examples (all levels; env.-dominated)")

    # (b) Random communities
    ax = axs[0, 1]
    Ns = sorted(agg)
    series = (("I_full", "P_full_gt1_given_pairs_ok", "non-composable, all levels", C[0], "o", "-"),
              ("I_phys", "P_full_gt1_given_pairs_ok", "non-composable, growth & density", C[0], "o", "--"),
              ("I_full", "P_her_gt1_given_full_ok", "non-hereditary, all levels", C[1], "s", "-"),
              ("I_phys", "P_her_gt1_given_full_ok", "non-hereditary, growth & density", C[1], "s", "--"))
    offsets = [-0.135, -0.045, 0.045, 0.135]
    for k, (key, q, nm, col, mk, ls) in enumerate(series):
        p = np.array([agg[N][key][q] for N in Ns], float)
        ax.errorbar(np.array(Ns) + offsets[k], 100 * p[:, 0], yerr=100 * np.abs(p[:, 1:].T - p[:, 0]),
                    color=col, marker=mk, ms=6.2, mec="white", mew=0.8, capsize=2.8, elinewidth=1.5, ls=ls, lw=1.8,
                    mfc=col if ls == "-" else "white", label=nm)
    ax.set_xticks(Ns); ax.set_xlim(1.7, 6.35); ax.set_xlabel(r"community size $N$"); ax.set_ylabel("frequency (%)"); ax.set_ylim(0, 68)
    ax.set_title("(b) random communities (protocol I)")
    ax.legend(fontsize=8.8, loc="upper left")

    # (c) Critical size N*
    ax = axs[1, 0]
    dh = {int(k): v for k, v in ns["diff_hist"].items()}
    ks = sorted(dh)
    ax.bar(ks, [dh[k] for k in ks], 0.78, color=[C[0] if abs(k) <= 1 else "#b6d5f8" for k in ks])
    ax.set_xlabel(r"$N^{*}$ observed $-$ predicted ($\lfloor 1/\langle D_{\mathrm{pair}}\rangle\rfloor$)")
    ax.set_ylabel("communities")
    ax.set_title(f"(c) additive critical size ($\\pm 1$: {100 * ns['within_pm1'][0]:.0f}%)")

    # (d) Soundness of budget certificate
    ax = axs[1, 1]
    keys = [("budget_I", "steady_footprint_naive", "I naive"),
            ("budget_I", "steady_footprint_with_precondition", "I + precondition"),
            ("budget_II", "steady_footprint_with_precondition", "II steady + precond."),
            ("budget_II", "bloom_footprint_with_precondition", "II bloom + precond.")]
    w = 0.20
    for k, (b, kk, nm) in enumerate(keys):
        v = [100 * agg[N][b][kk]["false_safe"] / max(agg[N][b][kk]["n_certified"], 1) for N in Ns]
        ax.bar(np.arange(len(Ns)) + (k - 1.5) * w, v, w * 0.9, color=C[k], label=nm)
        for i, x in enumerate(v):
            if x == 0:
                ax.text(i + (k - 1.5) * w, 0.25, "0", ha="center", va="bottom", fontsize=8.5, color=INK2, fontweight="bold")
    ax.set_xticks(range(len(Ns)), Ns); ax.set_xlabel(r"community size $N$")
    ax.set_ylabel("false-safe / certified (%)")
    ax.set_ylim(0, 20.5)
    ax.set_title("(d) soundness of exposure-budget certificate")
    ax.legend(fontsize=8.6, loc="upper left")
    savefig(fig, "fig6_multibody")


# ------------------------------------------------------------------ NEW Main Fig 6 (fig6_distribution_main: Tier 2 core 3 panels)
def fig6():
    S = load("E5/summary.json")
    o = S["ode"]; a = S["abm"]
    uA = np.array(o["grid"]["uA"]); uB = np.array(o["grid"]["uB"])
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.3), constrained_layout=True)

    # (a) Steady state: mean pinned at k, W1 moves
    ax = axs[0]
    w = np.array(o["static"]["w1"]); m = np.array(o["static"]["mean"])
    ax.plot(uA, w[:, 4], "o-", color=C[1], ms=5.5, label=r"$W_1/\delta$ (distribution)")
    ax.plot(uA, np.array(o["static"]["shape"])[:, 4], "x--", color=INK2, ms=5.5, label="shape term")
    ax.plot(uA, np.maximum(m[:, 4], 1e-17), "s-", color=C[0], ms=5.0, label=r"$|\Delta\,\mathrm{mean}\ \mu|/\delta$")
    ax.axhline(1, color=INK2, ls=":", lw=1.0); ax.axhline(1e-6, color=C[0], ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(1e-17, 35)
    ax.set_xlabel(f"sender activity $u_A$ (steady, $u_B={uB[4]:.2f}$)")
    ax.set_ylabel("deviation (tolerances)")
    ax.set_title(r"(a) mean pinned at $k$, distribution shifts")
    ax.legend(fontsize=8.5, loc="center right")

    # (b) Pulse memory (bistable vs monostable)
    ax = axs[1]
    c = [r for r in o["memory"] if "series" in r and r["model"] == "bistable" and r["kind"] == "pulse" and r["par"] == [2.0, 2.0]][0]
    mo = [r for r in o["memory"] if "series" in r and r["model"] == "monostable"][0]
    s = c["series"]
    ax.plot(s["t"], s["tx"], color=C[6], label="toxin / cal. tol. (bistable)")
    ax.plot(s["t"], s["w1"], color=C[1], lw=2.2, label=r"$W_1/\delta$ (bistable)")
    ax.plot(s["t"], np.maximum(s["mean"], 1e-12), color=C[0], label=r"$|\Delta\,\mathrm{mean}|/\delta$ (bistable)")
    ax.plot(mo["series"]["t"], mo["series"]["w1"], color=C[1], ls="--", label=r"$W_1/\delta$ (monostable, $u_A=4$)")
    ax.plot(mo["series"]["t"], mo["series"]["tx"], color=C[6], ls="--", lw=1.0)
    ax.axhline(1, color=INK2, ls=":", lw=1.0); ax.set_yscale("log"); ax.set_ylim(1e-4, 120)
    ax.set_xlabel("time (residence times)"); ax.set_ylabel("tolerances")
    ax.set_title(r"(b) hysteretic memory ($u_A$: $0\to 2\to 0$)")
    ax.legend(fontsize=8.2, loc="center right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # (c) Agent-based null calibration
    ax = axs[2]
    dn = np.array(a["null"]["D_null"])
    ax.hist(dn, bins=15, color="#b0b0b0", label=r"$D_{\mathrm{null}}$: alone vs alone (40 pairs)")
    ax.plot([a["null"]["q95"], a["null"]["q95"]], [0, 8.8], color=INK, ls="--", lw=1.6,
            label=f"95% null quantile = {a['null']['q95']:.3f}")
    cols_u = ["#f9c4a7", "#f49668", "#f47230", "#b83b0a"]
    for (u, e), col in zip(a["effects"].items(), cols_u):
        ax.plot([e["D_indep_mean"], e["D_indep_mean"]], [0, 8.8], color=col, lw=2.3,
                label=f"$u_A={u}$: $D={e['D_indep_mean']:.2f}$ ($|\\Delta\\bar\\mu|={e['late_mean_indep']:.3f}$)")
    ax.plot([1, 1], [0, 8.8], color=INK2, ls=":", lw=1.1); ax.set_xscale("log")
    ax.set_xlabel(r"$\sup_t W_1/\delta$ of growth rate ($10^4$ cells)")
    ax.set_ylabel("count"); ax.set_ylim(0, 15.6)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_title(r"(c) agent-based null calibration ($10^4$ cells)")
    ax.legend(fontsize=9.0, loc="upper right", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#dddddd", handlelength=1.5)
    savefig(fig, "fig6_distribution_main")


# ------------------------------------------------------------------ Main Fig 7 (fig8_protocols)
def fig7():
    e = load("E6/summary.json")
    fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.0, 1.08, 1.05]))

    # (a) Protocol I vs II
    ax = axs[0]
    fam = lambda n: n.split("_")[0] if not n.startswith("detox") and n != "mutual_inhibition" else ("detox" if n.startswith("detox") else "mutual")
    fams = []
    for n in e["scenarios"]:
        if fam(n) not in fams:
            fams.append(fam(n))
    cap = lambda v: 3e3 if (v == "inf" or v is None or not np.isfinite(v)) else max(v, 1e-3)
    for k, f in enumerate(fams):
        xs = [cap(r["D_I"]) for n, rows in e["scenarios"].items() if fam(n) == f for r in rows]
        ys = [cap(r["D_II"]) for n, rows in e["scenarios"].items() if fam(n) == f for r in rows]
        ax.scatter(xs, ys, s=28, color=C[k % 8], ec="white", lw=0.5, label=f, zorder=3)
    ax.plot([1e-3, 3e3], [1e-3, 3e3], color=INK2, lw=1.1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6e-4, 6e3); ax.set_ylim(6e-4, 6e3)
    ax.set_xlabel(r"$D_{\mathrm{I}}$ (steady step)"); ax.set_ylabel(r"$D_{\mathrm{II}}$ (invasion)")
    ax.set_title("(a) protocol I vs II")
    ax.legend(fontsize=8.4, ncol=2, loc="lower right", columnspacing=0.8, handletextpad=0.25)

    # (b) Inoculum dose response
    ax = axs[1]
    short_names = [
        r"PM1 $\varepsilon=0.01$, $(0.2,1)$",
        r"PM1 $\varepsilon=0.01$, $(0.6,8)$",
        r"PM2 $N_{\mathrm{in}}=0.66$",
        "detox",
        "relay",
        "PM4 KILL",
        "mutual inhib.",
    ]
    for k, c in enumerate(e["alpha_dose_response"]):
        a_ = [x["alpha"] for x in c["curve"]]; d_ = [x["pre"] for x in c["curve"]]
        lab = short_names[k] if k < len(short_names) else c["name"]
        ax.plot(a_, d_, color=C[k % 8], lw=2.0, label=lab)
    ax.axhline(1, color=INK2, lw=0.9, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"inoculum ratio $\alpha$"); ax.set_ylabel(r"$D_{\mathrm{II}}$ (pre-breakdown $\sup$)")
    ax.set_title("(b) inoculum dose response")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # (c) Irreversibility
    ax = axs[2]
    irr = e["irreversibility"]; nm = list(irr)
    pretty = {
        "PM1_eps0.002": r"PM1 $\varepsilon=0.002$",
        "PM1_eps0.005": r"PM1 $\varepsilon=0.005$",
        "PM1_eps0.01": r"PM1 $\varepsilon=0.01$",
        "PM2_Nin0.66": r"PM2 $N_{\mathrm{in}}=0.66$",
        "PM2prod_Nin0.66": r"PM2 mult. $N_{\mathrm{in}}=0.66$",
        "PM2_Nin0.7": r"PM2 $N_{\mathrm{in}}=0.70$",
        "PM2prod_Nin0.7": r"PM2 mult. $N_{\mathrm{in}}=0.70$",
        "PM4_COMP": "PM4 COMP",
        "PM4_INHIB": "PM4 INHIB",
        "PM4_KILL": "PM4 KILL",
        "PM4_FEED": "PM4 FEED",
        "relay": "relay",
        "detox": "detox",
        "detox_A_only": "detox (A only)",
        "mutual_inhibition": "mutual inhibition",
    }
    v = [max(irr[n]["D_irr_max"], 1e-6) for n in nm]
    ax.barh(range(len(nm)), v, 0.72, color=[C[1] if irr[n]["any_extinct"] else C[0] for n in nm])
    ax.set_yticks(range(len(nm)), [pretty.get(n, n) for n in nm], fontsize=8.8); ax.invert_yaxis()
    ax.set_xscale("log"); ax.axvline(1e-3, color=INK2, lw=0.9, ls="--")
    ax.set_xlabel(r"irreversibility $D_{\mathrm{irr}}$")
    ax.set_title("(c) removal irreversibility\n(orange = extinct at coupled eq.)", fontsize=10)
    savefig(fig, "fig8_protocols")


# ------------------------------------------------------------------ Main Fig 8 (fig7_empirical)
def fig8():
    d = load("R/empirical_piccardi.json")
    fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.5), constrained_layout=True, gridspec_kw=dict(width_ratios=[0.95, 1.25, 1.12]))

    # (a) C1 self-consistency screening
    ax = axs[0]
    sps = ["At", "Ct", "Ms", "Oa"]
    x = np.arange(len(sps)); w = 0.36
    aa_f = [100.0 * np.mean(d["AA"]["c1_monoculture"][sp]["day0_1_auc_frac"]) for sp in sps]
    mwf_f = [100.0 * np.mean(d["MWF"]["c1_monoculture"][sp]["day0_1_auc_frac"]) for sp in sps]
    aa_sd = [100.0 * np.std(d["AA"]["c1_monoculture"][sp]["day0_1_auc_frac"]) for sp in sps]
    mwf_sd = [100.0 * np.std(d["MWF"]["c1_monoculture"][sp]["day0_1_auc_frac"]) for sp in sps]
    ax.bar(x - w / 2, aa_f, w, yerr=aa_sd, color=C[0], capsize=2.5, label="AA (all 4 survive)")
    ax.bar(x + w / 2, mwf_f, w, yerr=mwf_sd, color=C[1], capsize=2.5, label="MWF (3/4 die)")
    for i, sp in enumerate(sps):
        if not d["MWF"]["c1_monoculture"][sp]["survives_all_reps"]:
            ax.text(x[i] + w / 2, mwf_f[i] + mwf_sd[i] + 2.5, "dies", ha="center", va="bottom", fontsize=8.5, color=C[1], fontweight="bold")
    ax.set_xticks(x, [r"$\mathit{At}$", r"$\mathit{Ct}$", r"$\mathit{Ms}$", r"$\mathit{Oa}$"], fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("day 0–1 share of monoculture AUC (%)")
    ax.set_title("(a) contract self-consistency (C1)")
    ax.legend(fontsize=8.6, loc="upper left")

    # (b) AA directed coalition deviations
    ax = axs[1]
    coal = d["AA"]["by_rule"]["range"]["auc"]["coalitions"]
    items = [
        ("Oa->Ct", r"$\mathit{Oa}\to\mathit{Ct}$", True),
        ("At->Ct", r"$\mathit{At}\to\mathit{Ct}$", False),
        ("Ms->Ct", r"$\mathit{Ms}\to\mathit{Ct}$", False),
        ("At+Oa->Ct", r"$\mathit{At}+\mathit{Oa}\to\mathit{Ct}$", True),
        ("At+Ms->Ct", r"$\mathit{At}+\mathit{Ms}\to\mathit{Ct}$", False),
        ("At->Oa", r"$\mathit{At}\to\mathit{Oa}$", False),
        ("Ct->Oa", r"$\mathit{Ct}\to\mathit{Oa}$", True),
        ("Ms->Oa", r"$\mathit{Ms}\to\mathit{Oa}$", False),
        ("At+Ct->Oa", r"$\mathit{At}+\mathit{Ct}\to\mathit{Oa}$", False),
        ("Ct+Ms->Oa", r"$\mathit{Ct}+\mathit{Ms}\to\mathit{Oa}$", True),
        ("At+Ct+Ms->Oa", r"$\mathit{At}+\mathit{Ct}+\mathit{Ms}\to\mathit{Oa}$", True),
    ]
    ax.axvspan(-1, 1, color="#eef4fc", zorder=0)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.axvline(-1, color=INK2, lw=0.9, ls="--"); ax.axvline(1, color=INK2, lw=0.9, ls="--")
    ax.axhline(4.5, color=GRID, lw=1.1)
    ys = np.arange(len(items))
    for yi, (k, lab, hi) in enumerate(items):
        rec = coal[k]
        col = C[1] if yi < 5 else C[0]
        lo, up = rec["z_boot95"]
        ax.plot([lo, up], [yi, yi], color=col, lw=2.3, alpha=0.82, zorder=2)
        ax.scatter(rec["z_reps"], [yi + 0.22] * len(rec["z_reps"]), s=26, facecolors="white",
                   edgecolors=col, lw=1.35, zorder=3)
        ax.plot(rec["z"], yi, "o", ms=7.0 if hi else 5.8, mfc=col, mec="#191919", mew=0.9, zorder=4)
    ax.set_yticks(ys, [it[1] for it in items], fontsize=10.0)
    ax.tick_params(axis="y", pad=6)
    ax.invert_yaxis()
    ax.set_xlabel(r"signed deviation $z$ of $\log_{10}\,\mathrm{AUC}$ (tol.)")
    ax.set_title(r"(b) AA coalitions: $\mathit{Ct}$ (top), $\mathit{Oa}$ (bottom)")
    ax.set_xlim(-4.35, 1.38)

    # (c) AA full coalition vs worst pair
    ax = axs[2]
    ax.axvline(1.0, color=INK2, lw=0.9, ls="--"); ax.axhline(1.0, color=INK2, lw=0.9, ls="--")
    ax.plot([0.06, 22], [0.06, 22], color=GRID, lw=1.1, zorder=0)
    r_auc = d["AA"]["by_rule"]["range"]["auc"]["receivers"]
    r_tim = d["AA"]["by_rule"]["range"]["time_sup"]["receivers"]
    ax.scatter([r["max_pair"] for r in r_auc], [r["v_full"] for r in r_auc], s=44, color=C[0], ec="white", lw=0.6, label="AUC", zorder=3)
    ax.scatter([r["max_pair"] for r in r_tim], [r["v_full"] for r in r_tim], s=40, marker="D", facecolors="none", edgecolors=C[1], lw=1.3, label=r"$\sup_t |\Delta\log_{10}\mathrm{CFU}|$", zorder=4)
    ax.annotate("Ct (AUC:\n2.76$\\to$0.20)", xy=(2.76, 0.20), xytext=(4.2, 0.20),
                fontsize=8.8, color=C[0], va="center", arrowprops=dict(arrowstyle="->", color=C[0], lw=1.0))
    ax.annotate("Ct (time:\n2.19$\\to$0.87)", xy=(2.19, 0.87), xytext=(4.2, 0.54),
                fontsize=8.8, color=C[1], va="center", arrowprops=dict(arrowstyle="->", color=C[1], lw=1.0))
    ax.annotate("Oa (AUC:\n0.91$\\to$1.74)", xy=(0.91, 1.74), xytext=(0.075, 2.0),
                fontsize=8.8, color=C[0], arrowprops=dict(arrowstyle="->", color=C[0], lw=1.0))
    ax.text(0.075, 14.0, "non-composable", fontsize=8.8, color=INK2)
    ax.text(19.5, 0.075, "non-hereditary", fontsize=8.8, color=INK2, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.06, 22); ax.set_ylim(0.06, 22)
    ax.set_xlabel(r"worst pairwise $\max_j v_i(\{j\})$")
    ax.set_ylabel(r"coalition $v_i(S\setminus\{i\})$")
    ax.set_title("(c) AA: coalition vs worst pair")
    ax.legend(fontsize=8.8, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    savefig(fig, "fig7_empirical")


# ------------------------------------------------------------------ SI Fig S1 (fig2_bridge)
def figS1():
    s = load("E0/summary.json")
    rows = [r for r in s["scenarios"] if r["leak"] > 0]
    names = {"yeast": r"$\mathit{S.\,cerevisiae}$", "ecoli": r"$\mathit{E.\,coli}$", "lactis": r"$\mathit{L.\,lactis}$", "cell": "growing cell"}
    short = {"yeast": "Sc", "ecoli": "Ec", "lactis": "Ll", "cell": "Cell"}
    cols = {"yeast": C[0], "ecoli": C[1], "lactis": C[2], "cell": C[6]}
    fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.3), constrained_layout=True)

    ax = axs[0]
    seen_rec = set()
    for r in rows:
        v = r["v2"]["alone10"]
        rec = r["receiver"]
        xs0, ys0 = [], []
        for lev in v["DA"]:
            dc = v["Dv1_same_tol"][lev]
            da = v["DA"][lev]
            if dc <= 0 or da <= 0:
                continue
            if v["M0"][lev] < 1e-6:
                xs0.append(dc); ys0.append(da)
            else:
                ax.loglog(dc, da, "^", color=cols[rec], mfc="none", ms=7.2, mew=1.4, zorder=4)
        ax.loglog(xs0, ys0, "o", color=cols[rec], ms=5.5, alpha=0.88,
                  label=names[rec] if rec not in seen_rec else None, zorder=3)
        seen_rec.add(rec)
    ax.plot([4e-4, 3e1], [4e-4, 3e1], color=INK2, ls=":", lw=1.1, zorder=1)
    ax.plot([], [], "o", color=INK2, ms=5.5, label=r"$M_0<10^{-12}$ (all 102 levels)")
    ax.plot([], [], "^", color=INK2, mfc="none", ms=6.8, mew=1.3, label=r"population ($M_0>0$)")
    ax.set_xlim(4e-4, 3e1); ax.set_ylim(4e-4, 3e1)
    ax.set_xlabel(r"coupled-baseline $D_{\mathrm{coupled}}$ (same tol.)")
    ax.set_ylabel(r"monoculture sender layer $D_A = M_A - M_0$")
    ax.set_title(r"(a) Statement (i): $D_A$ vs $D_{\mathrm{coupled}}$")
    ax.legend(fontsize=7.6, loc="upper left", ncol=1, handletextpad=0.3)

    ax = axs[1]
    x = np.arange(len(rows)); w = 0.2
    lab = [f"{short[r['receiver']]}\n{r['leak']:g}" for r in rows]
    ax.bar(x - 1.5 * w, [r["D_v1"] for r in rows], w, label=r"coupled ref.: $D_{\mathrm{coupled}}$", color="#888888")
    ax.bar(x - 0.5 * w, [r["D_removal"] for r in rows], w, label=r"coupled ref.: $D_{\mathrm{removal}}$", color="#cccccc")
    ax.bar(x + 0.5 * w, [max(r["v2"]["alone10"]["M0"].values()) for r in rows], w, label=r"alone ref.: $M_0$", color=C[1])
    ax.bar(x + 1.5 * w, [max(r["v2"]["alone10"]["DA"].values()) for r in rows], w, label=r"alone ref.: $D_A=M_A-M_0$", color=C[0])
    ax.set_yscale("log"); ax.set_ylim(1.5e-3, 5e2); ax.axhline(1, color=INK2, ls=":", lw=0.9)
    ax.set_xticks(x, lab, fontsize=7.2)
    ax.set_ylabel("tolerances"); ax.legend(fontsize=7.6, loc="upper left", ncol=2)
    ax.set_title(r"(b) coupled vs alone-referenced scores")

    ax = axs[2]
    seen = set()
    for r in rows:
        v = r["v2"]["alone10"]
        rec = r["receiver"]
        ax.loglog((1 - r["density_ratio"]) / 0.1, v["M0"]["population"], "o", color=cols[rec],
                  label=names[rec] if rec not in seen else None, ms=6.0)
        seen.add(rec)
        ax.loglog(max(v["Drem_same_tol"].values()), max(v["M0"].values()), "x", color=cols[rec], ms=6.5)
    ax.plot([1e-3, 1e2], [1e-3, 1e2], color=INK2, ls=":", lw=1.0)
    ax.legend(fontsize=8.2, loc="upper left")
    ax.set_xlabel(r"$(1 - \text{density ratio})/0.1$ ($\circ$);  $D_{\mathrm{removal}}$ ($\times$)")
    ax.set_ylabel(r"$M_0$ (population; all levels for $\times$)")
    ax.set_title(r"(c) presence cost: $M_0$ vs $D_{\mathrm{removal}}$")
    savefig(fig, "fig2_bridge")


# ------------------------------------------------------------------ SI Fig S2 (fig7_distribution: full 6-panel)
def figS2():
    S = load("E5/summary.json")
    o = S["ode"]; a = S["abm"]
    uA = np.array(o["grid"]["uA"]); uB = np.array(o["grid"]["uB"])
    fig, ax = plt.subplots(2, 3, figsize=(14.4, 8.6), constrained_layout=True)

    x = ax[0, 0]
    w = np.array(o["static"]["w1"]); m = np.array(o["static"]["mean"])
    x.plot(uA, w[:, 4], "o-", color=C[1], ms=5.5, label=r"$W_1/\delta$ of growth-rate distribution")
    x.plot(uA, np.array(o["static"]["shape"])[:, 4], "x--", color=INK2, ms=5.5, label="shape term")
    x.plot(uA, np.maximum(m[:, 4], 1e-17), "s-", color=C[0], ms=5.0, label=r"$|\Delta\,\mathrm{mean}\ \mu|/\delta$")
    x.axhline(1, color=INK2, ls=":", lw=0.9); x.axhline(1e-6, color=C[0], ls=":", lw=0.8)
    x.set_yscale("log"); x.set_ylim(1e-17, 30)
    x.set_xlabel(f"sender activity $u_A$ (steady state, $u_B={uB[4]:.2f}$)"); x.set_ylabel("deviation (tolerances)")
    x.set_title(r"(a) mean pinned at $k$, distribution shifts")
    x.legend(fontsize=8.2, loc="center right")

    x = ax[0, 1]
    M = np.array(o["dynamic"]["I"]["w1"]["sup"])
    im = x.pcolormesh(uB, uA, M, shading="nearest", cmap=SEQ, rasterized=True)
    x.contour(uB, uA, M, levels=[1.0], colors=[INK], linewidths=1.4)
    x.plot(o["grid"]["nominal"][1], o["grid"]["nominal"][0], "o", mfc="white", mec=INK, ms=6.5, mew=1.3)
    fl4 = o["dynamic"]["I"]["w1"]["four_layer"]
    x.set_title(f"(b) protocol I, $\\sup_t W_1/\\delta$: $M_0={fl4['M0']:.2f}$, $M_{{AB}}={fl4['M_AB']:.2f}$")
    x.set_xlabel(r"receiver load $u_B$"); x.set_ylabel(r"sender activity $u_A$")
    cb = fig.colorbar(im, ax=x, pad=0.02); cb.outline.set_visible(False)

    x = ax[0, 2]
    c = [r for r in o["memory"] if "series" in r and r["model"] == "bistable" and r["kind"] == "pulse" and r["par"] == [2.0, 2.0]][0]
    mo = [r for r in o["memory"] if "series" in r and r["model"] == "monostable"][0]
    s = c["series"]
    x.plot(s["t"], s["tx"], color=C[6], label="toxin / cal. tol. (bistable)")
    x.plot(s["t"], s["w1"], color=C[1], label=r"$W_1/\delta$ (bistable)")
    x.plot(s["t"], np.maximum(s["mean"], 1e-12), color=C[0], label=r"$|\Delta\,\mathrm{mean}|/\delta$ (bistable)")
    x.plot(mo["series"]["t"], mo["series"]["w1"], color=C[1], ls="--", label=r"$W_1/\delta$ (monostable, $u_A=4$)")
    x.plot(mo["series"]["t"], mo["series"]["tx"], color=C[6], ls="--", lw=1.0)
    x.axhline(1, color=INK2, ls=":", lw=0.9); x.set_yscale("log"); x.set_ylim(1e-4, 100)
    x.set_xlabel("time (residence times)"); x.set_ylabel("tolerances")
    x.set_title(r"(c) pulse memory ($u_A$: $0\to 2\to 0$, 2 res. times)")
    x.legend(fontsize=7.8, loc="center right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    x = ax[1, 0]
    for model, col in [("monostable", C[0]), ("bistable", C[1])]:
        xs = [r for r in o["memory"] if r["model"] == model and r["peak_w1"] > 1]
        x.scatter([r["peak_tx"] for r in xs], [r["memory_after_tx"] for r in xs], c=col, s=30,
                  marker="o", label=model + " (after sender returns)")
        xe = [r for r in xs if r["memory_after_env"] is not None]
        x.scatter([r["peak_tx"] for r in xe], [r["memory_after_env"] for r in xe], facecolors="none", edgecolors=col, s=60,
                  marker="s", label=model + " (after all env. returns)")
    x.axhline(1, color=INK2, ls=":", lw=0.9); x.set_xscale("log"); x.set_yscale("log"); x.set_ylim(0.2, 80)
    x.set_xlabel("peak toxin exposure (calibrated tolerances)")
    x.set_ylabel(r"duration of $W_1/\delta > 1$ (residence times)")
    x.set_title("(d) memory duration (top = censored at 40)")
    x.legend(fontsize=7.8, loc="center left")

    x = ax[1, 1]
    dn = np.array(a["null"]["D_null"])
    x.hist(dn, bins=15, color="#b0b0b0", label=r"$D_{\mathrm{null}}$: alone vs alone (40 pairs)")
    x.axvline(a["null"]["q95"], color=INK, ls="--", lw=1.4, label=f"95% quantile = {a['null']['q95']:.3f}")
    cols_u = ["#f9c4a7", "#f49668", "#f47230", "#b83b0a"]
    for (u, e), col in zip(a["effects"].items(), cols_u):
        x.axvline(e["D_indep_mean"], color=col, lw=1.9,
                  label=f"coupled, $u_A={u}$: $D={e['D_indep_mean']:.2f}$ ($|\\Delta\\bar\\mu|={e['late_mean_indep']:.3f}$)")
    x.axvline(1, color=INK2, ls=":", lw=1.0); x.set_xscale("log")
    x.set_xlabel(r"$\sup_t W_1/\delta$ of growth rate ($10^4$ cells)")
    x.set_ylabel("count"); x.set_ylim(0, 12.2)
    x.set_title("(e) agent-based null calibration")
    x.legend(fontsize=7.4, loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    x = ax[1, 2]
    f = a["floor"]["single_time_w1_over_delta"]
    ns = sorted(int(k) for k in f)
    x.loglog(ns, [f[str(n)]["mean"] for n in ns], "o-", color=C[0],
             label=f"single-time floor (slope {a['floor']['loglog_slope']:.2f})")
    x.set_xlabel("cells per sample"); x.set_ylabel(r"null $W_1/\delta$")
    x2 = x.twiny(); si = a["sup_inflation"]["mean_sup_vs_n_times"]
    ms_ = sorted(int(k) for k in si)
    x2.loglog(ms_, [si[str(m)] for m in ms_], "s--", color=C[1], label=r"$\sup$ over $m$ times ($10^4$ cells)")
    x2.set_xlabel(r"number of time points $m$ in $\sup$", color=C[1])
    x2.spines["top"].set_visible(True); x2.spines["top"].set_color(C[1]); x2.tick_params(axis="x", colors=C[1])
    h1, l1 = x.get_legend_handles_labels(); h2, l2 = x2.get_legend_handles_labels()
    x.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper center")
    x.set_title("(f) finite-sample floor and supremum inflation", pad=28)
    savefig(fig, "fig7_distribution")


# ------------------------------------------------------------------ SI Fig S3 (figS_E8: MWF diagnostic)
def figS3():
    d = load("R/empirical_piccardi.json")["MWF"]
    r_auc = d["by_rule"]["range"]["auc"]
    r_tim = d["by_rule"]["range"]["time_sup"]
    fig = plt.figure(figsize=(13.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0])

    # (a) Full-width top panel so all 28 coalition labels are large and legible
    ax = fig.add_subplot(gs[0, :])
    keys = list(r_auc["coalitions"].keys())
    zs = [r_auc["coalitions"][k]["z"] for k in keys]
    cols = [C[0] if k.count("+") == 0 else (C[1] if k.count("+") == 1 else C[7]) for k in keys]
    ax.bar(range(len(keys)), zs, width=0.72, color=cols)
    ax.axhline(1, color=INK2, ls=":", lw=1.0); ax.axhline(-1, color=INK2, ls=":", lw=1.0); ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(len(keys)), [k.replace("->", r"$\to$") for k in keys], rotation=48, ha="right", fontsize=8.8)
    ax.set_xlim(-0.7, len(keys) - 0.3)
    ax.set_ylabel(r"signed deviation of $\log_{10}\,\mathrm{AUC}$ (tol.)")
    ax.set_title("(a) MWF: all 28 directed coalitions (blue: 1 partner; orange: 2 partners; red: 3 partners)")

    ax = fig.add_subplot(gs[1, 0])
    ax.axvline(1, color=INK2, ls=":", lw=1.0); ax.axhline(1, color=INK2, ls=":", lw=1.0)
    ax.plot([0.08, 45], [0.08, 45], color=GRID, lw=1.1)
    ra = r_auc["receivers"]; rt = r_tim["receivers"]
    ax.scatter([r["max_pair"] for r in ra], [r["v_full"] for r in ra], s=42, color=C[0], ec="white", lw=0.6, label="AUC", zorder=3)
    ax.scatter([r["max_pair"] for r in rt], [r["v_full"] for r in rt], s=38, marker="D", facecolors="none", edgecolors=C[1], lw=1.2, label=r"$\sup_t |\Delta\log_{10}\mathrm{CFU}|$", zorder=4)
    ax.annotate("At+Ms+Oa (all die):\nAUC 0.43 vs time 4.47", xy=(1.76, 0.35), xytext=(3.0, 0.14),
                fontsize=8.8, color=C[0], arrowprops=dict(arrowstyle="->", color=C[0], lw=1.0))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 45); ax.set_ylim(0.08, 45)
    ax.set_xlabel(r"largest pairwise $v_i(\{j\})$"); ax.set_ylabel(r"coalition $v_i(S\setminus\{i\})$")
    ax.set_title("(b) MWF: coalition vs worst pair")
    ax.legend(fontsize=8.8, loc="upper left")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot([0.08, 25], [0.08, 25], color=GRID, lw=1.1)
    ax.scatter([r["sum_pair"] for r in ra], [r["v_full"] for r in ra], s=42,
               color=[C[1] if r["community"].count("+") == 2 else C[7] for r in ra], ec="white", lw=0.6, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 25); ax.set_ylim(0.08, 25)
    ax.set_xlabel(r"sum of pairwise $\sum_j v_i(\{j\})$"); ax.set_ylabel(r"coalition $v_i(S\setminus\{i\})$")
    ax.set_title("(c) MWF: coalition vs sum of pairs")
    savefig(fig, "figS_E8")


# ------------------------------------------------------------------ Main Fig 4 (fig5_mechanism_profiles: signed profiles + replay residual + tube test)
def fig4():
    e = load("E3/summary.json")
    cz = load("R/classify.json")
    rp = cz["replay_residual"]
    mechs = ["XENO", "COMP", "INHIB", "ACID", "ANALOG", "KILL", "FEED"]
    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.05, 1.25, 1.0]))

    # (a) Median signed steady deviation
    ax = axs[0]
    M = np.array([e["by_mech"][m]["median_triple_static"] for m in mechs], float)
    M_plot = np.sign(M) * np.log10(1.0 + np.abs(M) / 1e-3)
    vm = float(np.abs(M_plot).max())
    cmap_div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#f6f7f9", "#f49668", "#c23b0a"])
    ax.imshow(M_plot, cmap=cmap_div, vmin=-vm, vmax=vm, aspect="auto")
    for i in range(len(mechs)):
        for j in range(3):
            v = M[i, j]
            txt = "0" if abs(v) <= 1e-9 else f"{v:+.2g}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.6,
                    color="white" if abs(M_plot[i, j]) > 0.65 * vm else INK)
    ax.set_xticks(range(3), ["residual $S$", "growth rate", "density"], fontsize=9.6)
    ax.set_yticks(range(len(mechs)), mechs, fontsize=9.6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) median signed steady $z$\n(300 parameter draws / mech.)", fontsize=10.2)

    # (b) Trajectory replay completeness residual (full declaration vs omitted chemical)
    ax = axs[1]
    ms_ = [m for m in mechs if m != "XENO"]
    for k, m in enumerate(ms_):
        q_full = rp[m]["full_declaration_residual_over_d"]
        f_full = 100.0 * rp[m]["full_declaration_flagged"][0]
        is_direct = (m == "KILL")
        col_f = C[7] if is_direct else C[0]
        y_off = -0.14 if "substrate_only_residual_over_d" in rp[m] else 0.0
        ax.plot([q_full[0], q_full[2]], [k + y_off, k + y_off], color=col_f, lw=2.6, solid_capstyle="round")
        ax.plot(q_full[1], k + y_off, "o", ms=7.2, mfc=col_f, mec="white", mew=1.1,
                label="full declaration (mediated)" if m == "COMP" else ("full declaration (direct KILL)" if is_direct else None))
        if "substrate_only_residual_over_d" in rp[m]:
            q_sub = rp[m]["substrate_only_residual_over_d"]
            ax.plot([q_sub[0], q_sub[2]], [k + 0.16, k + 0.16], color=C[1], lw=2.6, solid_capstyle="round")
            ax.plot(q_sub[1], k + 0.16, "s", ms=6.8, mfc=C[1], mec="white", mew=1.1,
                    label="omitted chemical ($S$ only)" if m == "INHIB" else None)
            ax.text(14.0, k + 0.16, "100% flagged", va="center", ha="left", fontsize=8.8, color=C[1], fontweight="bold")
        elif is_direct:
            ax.text(14.0, k, "100% flagged", va="center", ha="left", fontsize=8.8, color=C[7], fontweight="bold")
        else:
            ax.text(14.0, k, f"{f_full:.0f}% flagged", va="center", ha="left", fontsize=8.8, color=INK2)
    ax.axvline(0.1, color=INK2, lw=1.0, ls="--")
    ax.set_yticks(range(len(ms_)), ms_, fontsize=9.6); ax.invert_yaxis(); ax.set_xscale("log")
    ax.set_xlim(1e-5, 220)
    ax.set_xticks([1e-4, 1e-2, 1e-1, 1e0, 1e1])
    ax.set_xlabel(r"replay residual / $D_{\mathrm{phys}}$ (5–50–95%)")
    ax.set_title("(b) trajectory replay completeness check\n(threshold = 10% of deviation)", fontsize=10.2)
    ax.legend(fontsize=8.2, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # (c) Mediation inequality tightness
    ax = axs[2]
    ms_ = [m for m in mechs if e["by_mech"][m]["n_active"] > 0]
    for k, m in enumerate(ms_):
        q = e["by_mech"][m]["kappa_quantiles"]
        if q[1] is None or not np.isfinite(q[1]):
            continue
        ax.plot([q[0], q[2]], [k, k], color=C[0], lw=2.5, solid_capstyle="round")
        ax.plot(q[1], k, "o", ms=7.8, mfc=C[0], mec="white", mew=1.2)
        h = e["by_mech"][m]["mediation_holds"]
        ax.text(1.16, k, f"holds {100 * h[0]:.0f}%", va="center", ha="left", fontsize=9.6, color=INK)
    ax.set_yticks(range(len(ms_)), ms_, fontsize=9.6); ax.invert_yaxis(); ax.set_xscale("log")
    ax.set_xlim(0.025, 4.2)
    ax.set_xticks([0.05, 0.1, 0.3, 1.0])
    ax.set_xticklabels(["0.05", "0.1", "0.3", "1"], fontsize=9.6)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(1, color=INK2, lw=1.0, ls="--")
    ax.set_xlabel(r"tightness $\kappa$ (5–50–95%)")
    ax.set_title("(c) tube-test mediation bound\n(clamped extrema)", fontsize=10.2)
    savefig(fig, "fig5_mechanism_profiles")


# ------------------------------------------------------------------ SI Fig S2 (figS_rf_noise: RF classification benchmark moved to SI)
def figS_rf():
    cz = load("R/classify.json")
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.2), constrained_layout=True)
    sig = ["0.0", "0.1", "0.3", "1.0"]
    for k, (nm, lab_, ls_, mk) in enumerate((("all_features", "steady + transient (60 feat.)", "-", "o"),
                                             ("static_only", "steady values only", "--", "s"))):
        a = np.array([cz["noise"][s_][nm]["acc7"] for s_ in sig])
        ax.errorbar(range(len(sig)), a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]],
                    color=C[k], ls=ls_, marker=mk, ms=6.8, mec="white", mew=1.0, lw=2.2, capsize=3.0, label=lab_)
        ax.text(len(sig) - 1 + 0.08, a[-1, 0], f"{a[-1, 0]:.2f}", va="center", fontsize=9.6, color=INK, fontweight="bold")
    cr = cz["cross_model_tier0"]["results"]
    a = np.array([cr["0.0"]["acc5"], cr["0.3"]["acc5"]])
    ax.errorbar([0, 2], a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]],
                color=C[2], ls=":", marker="^", ms=7.5, mec="white", mew=1.0, lw=2.2, capsize=3.0,
                label="Tier 1 $\\to$ Tier 0 transfer (5 classes)")
    ax.set_xticks(range(len(sig)), ["0", "0.1", "0.3", "1"])
    ax.set_xlim(-0.3, len(sig) - 0.35); ax.set_ylim(0.50, 1.03)
    ax.set_xlabel("measurement noise (tolerances)"); ax.set_ylabel("5-fold CV accuracy")
    ax.legend(fontsize=9.0, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    ax.set_title("Random-forest single-mechanism accuracy under Gaussian noise", fontsize=10.5)
    savefig(fig, "figS_rf_noise")


if __name__ == "__main__":
    which = sys.argv[1:] or ["2", "3", "4", "5", "6", "7", "8", "S1", "S2", "S3", "Srf"]
    mp = {"2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "8": fig8,
          "S1": figS1, "S2": figS2, "S3": figS3, "Srf": figS_rf}
    for w in which:
        mp[w]()
