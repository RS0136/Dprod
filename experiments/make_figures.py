"""図 3〜6・8 を results/ の要約ファイルだけから生成する（図 2・7・S は各実験スクリプトが生成）。
使い方： ../.venv/bin/python make_figures.py [3 4 5 6 8]
"""
from __future__ import annotations

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

from common import ROOT

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # 固定順のカテゴリ色
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f9b08e", "#c9501a"])
for f in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "Yu Gothic", "Meiryo"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
JP = plt.rcParams["font.family"] != ["sans-serif"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
                     "axes.grid": False, "lines.linewidth": 2, "axes.unicode_minus": False})


def T(jp, en):
    return jp if JP else en


def load(p):
    return json.load(open(os.path.join(ROOT, "results", p)))


def fl(x):
    return np.array([[np.inf if v == "inf" else (np.nan if v is None else v) for v in r] for r in x], float)


PAPER = os.environ.get("DPROD_PAPER") == "1"   # 論文用：題を外し、記号を数式表記にして paper/figures に PDF で出す
_REP = [(r"M_AB", r"$M_{AB}$"), (r"M_A\b", r"$M_A$"), (r"M_B\b", r"$M_B$"), (r"M_0", r"$M_0$"), (r"M0", r"$M_0$"),
        (r"u_A\*", r"$u_A^{*}$"), (r"u_A\b", r"$u_A$"), (r"u_B\b", r"$u_B$"), (r"N_in", r"$N_{\\mathrm{in}}$"),
        (r"D_env", r"$D_{\\mathrm{env}}$"), (r"D_phys", r"$D_{\\mathrm{phys}}$"), (r"D_irr", r"$D_{\\mathrm{irr}}$"),
        (r"D_II", r"$D_{\\mathrm{II}}$"), (r"D_I\b", r"$D_{\\mathrm{I}}$"), (r"<=", r"$\\leq$"), (r"\+-", r"$\\pm$"),
        (r"\bkappa\b", r"$\\kappa$"), (r"\balpha\b", r"$\\alpha$"), (r"N\* ", r"$N^{*}$ "), (r" x level", r" $\\times$ level"),
        (r"_eps", r" $\\varepsilon$="), (r"_Nin", r" $N_{\\mathrm{in}}$="), (r"_", " ")]


def _rep(t):
    if "$" in t:
        return t
    for i, (a, _) in enumerate(_REP):
        t = re.sub(a, "\x00%d\x01" % i, t)
    return re.sub("\x00(\\d+)\x01", lambda m: _REP[int(m.group(1))][1].replace("\\\\", "\\"), t)


def out(fig, name):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    if PAPER:
        from matplotlib.ticker import FixedFormatter
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
            fig._suptitle.set_in_layout(False)
        fig.canvas.draw()
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                lab = [t.get_text() for t in axis.get_ticklabels()]
                new = [_rep(x) for x in lab]
                if new != lab:
                    axis.set_ticks(axis.get_ticklocs())
                    axis.set_ticklabels(new)
        for t in fig.findobj(matplotlib.text.Text):
            if t.get_text():
                t.set_text(_rep(t.get_text()))
        d = os.path.join(ROOT, "paper", "figures")
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.join(d, name + ".png"), dpi=110, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(os.path.join(ROOT, "figures", name + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def heat(ax, x, y, s, title, xl, yl, vmax=None, logx=False, nominal=None, boxes=None, star=None):
    s = np.where(np.isfinite(s), s, np.nanmax(s[np.isfinite(s)]))
    vmax = vmax or max(2.0, float(np.nanmax(s)))
    im = ax.pcolormesh(x, y, s.T, cmap=SEQ, vmin=0, vmax=vmax, shading="nearest", rasterized=True)
    if np.nanmin(s) < 1 < np.nanmax(s):
        cs = ax.contour(x, y, s.T, levels=[1.0], colors=[INK], linewidths=1.6)
        ax.clabel(cs, fmt="s = 1", fontsize=7.5)
    if nominal is not None:
        ax.axvline(nominal[0], color="white", lw=1.0, ls=(0, (4, 3))); ax.axhline(nominal[1], color="white", lw=1.0, ls=(0, (4, 3)))
        ax.plot(*nominal, "o", ms=6, mfc="white", mec=INK, mew=1.2)
    for b in boxes or []:
        ax.add_patch(Rectangle((b["uA"][0], b["uB"][0]), b["uA"][1] - b["uA"][0], b["uB"][1] - b["uB"][0], fill=False, ec=C[1], lw=1.3))
    if star is not None:
        ax.plot(*star, marker="*", ms=12, mfc=C[1], mec="white", mew=0.8, ls="none")
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
    cb = plt.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
    return im


# ------------------------------------------------------------------ 図 3
def fig3():
    e0 = load("E1_tier0/summary.json"); e1 = load("E1_tier1/summary.json")
    uA, uB = np.array(e0["grid"]["uA"]), np.array(e0["grid"]["uB"])
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.0), constrained_layout=True)
    for j, (l, nm) in enumerate((("env", T("環境", "environment")), ("cell", T("細胞", "cell")), ("pop", T("集団", "population")))):
        x = e0["eps0.002_I"]["levels"][l]
        s = fl(x["s"]); a = x["argmax"]
        heat(axs[0, j], uA, uB, s, f"Tier 0 (ε=0.002, I)  {nm}\nM_AB={x['MAB']:.2f}, M_A={x['MA']:.2f}, M_B={x['MB']:.2f}",
             T("送り手の活動 u_A", "sender activity u_A"), T("受け手の負荷 u_B", "receiver load u_B"), logx=True,
             nominal=e0["grid"]["nominal"], boxes=x["pareto"], star=(uA[a[0]], uB[a[1]]))
    # 下段：ツイン N_in=480。内部階層（Liebig、I）と、侵入後の成長率（Liebig・積型、II）
    tw = load("R/twin.json"); u = np.array(tw["grid"]["u"])
    for j, (key, ob, nm) in enumerate((("Nin480_liebig_I", "internal", T("Liebig, I  内部階層", "Liebig, I  internal levels")),
                                        ("Nin480_liebig_II", "cell:lam", T("Liebig, II  成長率", "Liebig, II  growth rate")),
                                        ("Nin480_product_II", "cell:lam", T("積型, II  成長率", "multiplicative, II  growth rate")))):
        x = tw[key]; s = fl(x["grids"][ob]); f = x["obs"][ob]
        ia, ib = np.unravel_index(int(np.argmax(s)), s.shape)
        z = lambda v: "0" if v < 1e-8 else f"{v:.2g}"
        heat(axs[1, j], u, u, s, f"Tier 1  N_in=480  {nm}\nM_AB={f['MAB']:.3g}, M_A={z(f['MA'])}, M_B={z(f['MB'])}",
             "u_A", "u_B", nominal=tw["grid"]["nominal"], boxes=x["pareto"][ob], star=(u[ia], u[ib]), vmax=max(2.0, min(100.0, float(np.nanmax(s[np.isfinite(s)])))))
    fig.suptitle(T("図 3  積集合マップ：色＝点ごとの偏差 s(u_A,u_B)。白破線＝OFAT の十字（公称点○）、★＝同時最悪点、黒線＝s=1、橙の枠＝契約の極大長方形",
                   "Fig 3  Product-set maps: colour = pointwise deviation s. White dashes = OFAT cross (nominal o), star = joint worst case, black = s=1, orange = maximal contract boxes"),
                 fontsize=10, x=0.01, ha="left")
    out(fig, "fig3_product_map")


# ------------------------------------------------------------------ 図 4
def fig4():
    e = load("E2/summary.json")
    cfgs = [c for c in e["configs"] if c["mech"] == "COMP_N" and c["rule"] == "liebig"]
    cfgs.sort(key=lambda c: -c["Nin"])
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    # (a) 成分 × 階層の行列（N_in=480、プロトコル I）
    c480 = [c for c in cfgs if c["Nin"] == 480.0][0]
    levs = [l for l in ("env", "info", "met", "reg", "cell", "pop") if l in c480["matrix_I"]]
    comps = ["M0", "MA", "MB", "MAB"]
    M = np.array([[c480["matrix_I"][l][q] if c480["matrix_I"][l][q] != "inf" else np.inf for q in comps] for l in levs], float)
    ax = axs[0]
    im = ax.imshow(np.clip(M, 1e-3, 1e3), cmap=SEQ, norm=LogNorm(1e-3, 1e3), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "∞" if np.isinf(v) else ("<1e-6" if v < 1e-6 else f"{v:.2g}"), ha="center", va="center",
                    color="white" if v > 3 else INK, fontsize=8.5)
    ax.set_xticks(range(4), ["M_0", "M_A", "M_B", "M_AB"]); ax.set_yticks(range(len(levs)), levs)
    ax.set_title(T("(a) 成分 × 階層（Tier 1、N_in=480、I）", "(a) component x level (Tier 1, N_in=480, I)"))
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = plt.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False)
    # (b) (D_env, D_phys) の象限：T-conv と T-cal
    ax = axs[1]
    quad = np.zeros((2, 2), int)        # [env>1][phys>1]
    nonfin = 0
    for k, c in enumerate(cfgs):
        for pr, mk in (("I", "o"), ("II", "^")):
            E = fl(c[f"Denv_cal_{pr}"]).ravel(); P = fl(c[f"Dphys_{pr}"]).ravel()
            okE = np.isfinite(E)
            nonfin += int((~np.isfinite(P) & okE).sum())
            Pp = np.where(np.isfinite(P), P, 1e3)          # 破綻（∞）は上端に描く
            ax.scatter(np.clip(E[okE], 1e-2, 30), np.clip(Pp[okE], 1e-12, 1e3), s=15, marker=mk, color=C[k], alpha=0.85, lw=0.4, ec="white",
                       label=f"N_in={c['Nin']:.0f}" if pr == "I" else None)
            for e_, p_ in zip(E[okE], Pp[okE]):
                quad[int(e_ > 1), int(p_ > 1)] += 1
    ax.axvline(1, color=INK2, lw=0.8); ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-2, 30); ax.set_ylim(3e-13, 3e3)
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6))
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=1000, numticks=7))
    for (ie, ip), (xx, yy, ha, va) in {(0, 0): (0.03, 0.03, "left", "bottom"), (1, 0): (0.97, 0.03, "right", "bottom"),
                                       (0, 1): (0.03, 0.97, "left", "top"), (1, 1): (0.97, 0.97, "right", "top")}.items():
        ax.text(xx, yy, f"n={quad[ie, ip]}", transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=INK2)
    ax.set_xlabel(T("D_env（曝露較正の許容幅 T-cal）", "D_env (exposure-calibrated tolerance)")); ax.set_ylabel("D_phys")
    ax.set_title(T("(b) 環境と生理の象限（○ I、△ II）", "(b) environment vs physiology quadrants"))
    ax.legend(fontsize=7.5, loc="center left", handletextpad=0.2, bbox_to_anchor=(0.0, 0.42))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # (c) 予算境界：観測と予測
    ax = axs[2]
    ok_ = lambda b: isinstance(b["observed"], (int, float)) and isinstance(b["predicted"], (int, float)) and np.isfinite(b["observed"]) and np.isfinite(b["predicted"])
    b1 = [b for b in e["boundary_tier1"] if ok_(b)]; b0 = [b for b in e["boundary_tier0"] if ok_(b)]
    ax.scatter([b["predicted"] for b in b0], [b["observed"] for b in b0], s=42, color=C[0], ec="white", lw=1, label="Tier 0", zorder=3)
    ax.scatter([b["predicted"] for b in b1], [b["observed"] for b in b1], s=42, color=C[1], ec="white", lw=1, marker="s", label="Tier 1", zorder=3)
    lim = [0, max([b["predicted"] for b in b0 + b1] + [b["observed"] for b in b0 + b1]) * 1.1]
    ax.plot(lim, lim, color=INK2, lw=1); ax.fill_between(lim, [0.9 * v for v in lim], [1.1 * v for v in lim], color=GRID, zorder=0)
    ax.set_xlabel(T("予算不等式が予測する切替境界 u_A*", "predicted switching boundary u_A*")); ax.set_ylabel(T("観測された境界", "observed boundary"))
    ax.set_title(T("(c) 律速の切替境界（灰帯＝±10%）", "(c) switching boundary (band = +-10%)")); ax.legend(loc="upper left")
    out(fig, "fig4_matrix_quadrants")


# ------------------------------------------------------------------ 図 5
def fig5():
    e = load("E3/summary.json")
    mechs = [m for m in ("XENO", "COMP", "INHIB", "ACID", "ANALOG", "KILL", "FEED") if m in e["by_mech"]]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    ax = axs[0]
    med = np.array([e["by_mech"][m]["median_triple_static"] for m in mechs], float)
    sg = np.sign(med) * np.log10(1 + np.abs(med) / 1e-3)
    vm = np.abs(sg).max()
    im = ax.imshow(sg, cmap=DIV, vmin=-vm, vmax=vm, aspect="auto")
    for i in range(len(mechs)):
        for j in range(3):
            ax.text(j, i, f"{med[i, j]:+.2g}" if abs(med[i, j]) > 1e-9 else "0", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [T("残存基質", "residual S"), T("成長率", "growth rate"), T("密度", "density")]); ax.set_yticks(range(len(mechs)), mechs)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_title(T("(a) 定常の符号つき偏差 z（中央値、300 抽出）", "(a) signed steady deviation z (median of 300 draws)"))
    # (b) 測定雑音に対する同定精度（0.1 許容幅未満は 0、破綻抽出を除く）
    ax = axs[1]
    cz = load("R/classify.json")
    sig = ["0.0", "0.1", "0.3", "1.0"]
    for k, (nm, lab_, ls_, mk) in enumerate((("all_features", T("全特徴（定常＋過渡）", "steady and transient"), "-", "o"),
                                           ("static_only", T("定常値のみ", "steady values only"), "--", "s"))):
        a = np.array([cz["noise"][s_][nm]["acc7"] for s_ in sig])
        ax.errorbar(range(len(sig)), a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], color=C[k], ls=ls_, marker=mk, ms=6, mec="white", mew=1.0, lw=2, capsize=2, label=lab_)
        ax.text(len(sig) - 1 + 0.08, a[-1, 0], f"{a[-1, 0]:.2f}", va="center", fontsize=8.5, color=INK)
    cr = cz["cross_model_tier0"]["results"]
    xs = [0, 2]; a = np.array([cr["0.0"]["acc5"], cr["0.3"]["acc5"]])
    ax.errorbar(xs, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], color=C[2], ls=":", marker="^", ms=7, mec="white", mew=1.0, lw=2, capsize=2,
                label=T("別モデルへの転移（符号クラス）", "transfer to Tier 0 (sign class)"))
    ax.set_xticks(range(len(sig)), ["0", "0.1", "0.3", "1"]); ax.set_xlim(-0.3, len(sig) - 0.45); ax.set_ylim(0.5, 1.02)
    ax.set_xlabel(T("測定雑音（許容幅単位）", "measurement noise (tolerances)")); ax.set_ylabel(T("交差検証の精度", "accuracy"))
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.set_title(T("(b) 雑音に対する同定精度", "(b) accuracy against measurement noise"))
    # (c) 媒介不等式の締まり具合
    ax = axs[2]
    ms_ = [m for m in mechs if e["by_mech"][m]["n_active"] > 0]
    for k, m in enumerate(ms_):
        q = e["by_mech"][m]["kappa_quantiles"]
        if q[1] is None or not np.isfinite(q[1]):
            continue
        ax.plot([q[0], q[2]], [k, k], color=C[0], lw=2, solid_capstyle="round"); ax.plot(q[1], k, "o", ms=7, mfc=C[0], mec="white", mew=1.2)
        h = e["by_mech"][m]["mediation_holds"]
        ax.text(1.02, k, f"{T('成立', 'holds')} {100 * h[0]:.0f}%", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(ms_)), ms_); ax.invert_yaxis(); ax.set_xscale("log")
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xlabel(T("締まり具合 κ（5–50–95% 分位）", "tightness kappa (5-50-95%)"))
    ax.set_title(T("(c) 媒介不等式（チューブ試験）", "(c) mediation inequality (tube test)"))
    out(fig, "fig5_mechanism_profiles")


# ------------------------------------------------------------------ 図 6
def fig6():
    de = load("E4/design_examples.json"); ns = load("E4/nstar.json")
    agg = {}
    for N in (2, 3, 4, 5, 6):
        p = os.path.join(ROOT, f"results/E4/communities_N{N}.json")
        if os.path.exists(p):
            agg[N] = json.load(open(p))["aggregate"]
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.9), constrained_layout=True)
    # (a) 設計例：v(C)
    ax = axs[0]
    names = ["relay", "detox", "buffer", "neutralise"]; lab = [T("リレー", "relay"), T("解毒", "detox"), T("緩衝", "buffer"), T("中和", "neutralise")]
    w = 0.26
    for k, (cset, nm) in enumerate((("A", "{A}"), ("C", "{C}"), ("AC", "{A,C}"))):
        v = [de[n]["I"]["v"][cset] if de[n]["I"]["v"][cset] > 1e-6 else np.nan for n in names]   # 1e-6 未満（構造的ゼロ）は描かない
        ax.bar(np.arange(4) + (k - 1) * w, v, w * 0.9, color=C[k], label=nm)
    ax.axhline(1, color=INK2, lw=0.8); ax.set_yscale("log"); ax.set_ylim(1e-3, 2e3)
    ax.set_xticks(range(4), lab); ax.set_ylabel(T("連合関数 v(C)（I）", "coalition value v(C), protocol I")); ax.legend(ncol=3, fontsize=8, loc="upper center")
    ax.set_title(T("(a) 設計例：ペアと 3 体", "(a) designed examples"))
    # (b) 非合成性・非遺伝性の確率
    ax = axs[1]
    Ns = sorted(agg)
    series = (("I_full", "P_full_gt1_given_pairs_ok", T("非合成・全階層", "non-composable, all levels"), C[0], "o", "-"),
              ("I_phys", "P_full_gt1_given_pairs_ok", T("非合成・成長率と密度", "non-composable, growth and density"), C[0], "o", "--"),
              ("I_full", "P_her_gt1_given_full_ok", T("非遺伝・全階層", "non-hereditary, all levels"), C[1], "s", "-"),
              ("I_phys", "P_her_gt1_given_full_ok", T("非遺伝・成長率と密度", "non-hereditary, growth and density"), C[1], "s", "--"))
    for k, (key, q, nm, col, mk, ls) in enumerate(series):
        p = np.array([agg[N][key][q] for N in Ns], float)
        ax.errorbar(np.array(Ns) + (k - 1.5) * 0.06, 100 * p[:, 0], yerr=100 * np.abs(p[:, 1:].T - p[:, 0]), color=col, marker=mk, ms=5.5, mec="white",
                    capsize=0, ls=ls, lw=1.6, mfc=col if ls == "-" else "white", label=nm)
    ax.set_xticks(Ns); ax.set_xlabel(T("群集サイズ N", "community size N")); ax.set_ylabel("%"); ax.set_ylim(bottom=0)
    ax.set_title(T("(b) 無作為群集（I）", "(b) random communities, protocol I")); ax.legend(fontsize=7, loc="upper left")
    # (c) N* の予測との差
    ax = axs[2]
    dh = {int(k): v for k, v in ns["diff_hist"].items()}
    ks = sorted(dh)
    ax.bar(ks, [dh[k] for k in ks], 0.8, color=[C[0] if abs(k) <= 1 else "#b6d5f8" for k in ks])
    ax.set_xlabel(T("N*（観測）− floor(1/<D_pair>)", "N* observed - predicted")); ax.set_ylabel(T("群集の数", "communities"))
    ax.set_title(T(f"(c) 臨界サイズ：±1 以内 {100 * ns['within_pm1'][0]:.0f}%", "(c) critical size"))
    # (d) 予算認証：偽の安全
    ax = axs[3]
    keys = [("budget_I", "steady_footprint_naive", T("I 素朴", "I naive")), ("budget_I", "steady_footprint_with_precondition", T("I 前提つき", "I +precond.")),
            ("budget_II", "steady_footprint_with_precondition", T("II 定常足跡＋前提", "II steady+precond.")), ("budget_II", "bloom_footprint_with_precondition", T("II ブルーム補正＋前提", "II bloom+precond."))]
    w = 0.2
    for k, (b, kk, nm) in enumerate(keys):
        v = [100 * agg[N][b][kk]["false_safe"] / max(agg[N][b][kk]["n_certified"], 1) for N in Ns]
        ax.bar(np.arange(len(Ns)) + (k - 1.5) * w, v, w * 0.9, color=C[k], label=nm)
        for i, x in enumerate(v):
            if x == 0:
                ax.text(i + (k - 1.5) * w, 0.12, "0", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(Ns)), Ns); ax.set_xlabel("N"); ax.set_ylabel(T("偽の安全 / 認証数（%）", "false-safe / certified (%)"))
    ax.set_title(T("(d) 予算認証の健全性", "(d) soundness of budget certification")); ax.legend(fontsize=7.5)
    out(fig, "fig6_multibody")


# ------------------------------------------------------------------ 図 8
def fig8():
    e = load("E6/summary.json")
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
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
        ax.scatter(xs, ys, s=22, color=C[k % 8], ec="white", lw=0.5, label=f, zorder=3)
    ax.plot([1e-3, 3e3], [1e-3, 3e3], color=INK2, lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(T("D_I（定常ステップ）", "D_I (steady step)")); ax.set_ylabel(T("D_II（侵入）", "D_II (invasion)"))
    p = e["tier0_library"]["P_DII_ge_DI"]
    ax.set_title(T(f"(a) I 対 II：D_II ≥ D_I は {100 * p[0]:.0f}%（n={e['tier0_library']['n']}）", "(a) protocol I vs II")); ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax = axs[1]
    for k, c in enumerate(e["alpha_dose_response"]):
        a = [x["alpha"] for x in c["curve"]]; d = [x["pre"] for x in c["curve"]]
        ax.plot(a, d, color=C[k % 8], label=f"{c['name']} u={c['u']}")
    ax.axhline(1, color=INK2, lw=0.8); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(T("接種比 α", "inoculum ratio alpha")); ax.set_ylabel(T("D_II（破綻前の最大偏差）", "D_II (pre-breakdown sup)"))
    ax.set_title(T("(b) 接種比の用量応答", "(b) inoculum dose response")); ax.legend(fontsize=6.8, loc="upper left")
    ax = axs[2]
    irr = e["irreversibility"]; nm = list(irr)
    v = [max(irr[n]["D_irr_max"], 1e-6) for n in nm]
    ax.barh(range(len(nm)), v, 0.7, color=[C[1] if irr[n]["any_extinct"] else C[0] for n in nm])
    ax.set_yticks(range(len(nm)), nm, fontsize=7.5); ax.invert_yaxis(); ax.set_xscale("log"); ax.axvline(1e-3, color=INK2, lw=0.8)
    ax.set_xlabel("D_irr"); ax.set_title(T("(c) 不可逆性（橙＝結合平衡で受け手が絶滅）", "(c) irreversibility (orange = receiver extinct at coupled eq.)"))
    out(fig, "fig8_protocols")


if __name__ == "__main__":
    which = sys.argv[1:] or ["3", "4", "5", "6", "8"]
    for w in which:
        try:
            globals()["fig" + w]()
        except Exception as ex:   # 1 枚の失敗で他を止めない
            import traceback; traceback.print_exc()
            print("FAILED fig", w, repr(ex))
