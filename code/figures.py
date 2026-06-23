#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文全部图表（英文，出版质量）。从 CSV / 闭式解生成，PDF+PNG 双格式。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from theory import DATA, Params, F, F_SHADOW, _tuple, solve_regime

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

C_DESTROY = "#b2182b"
C_INTERIOR = "#e08214"
C_REFURB = "#1b7837"
C_PLANNER = "#2166ac"
C_BAN = "#762a83"
C_GRAY = "#666666"


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)
    print(f"  {name}")


# ------------------------------------------------------------------ fig1 模型时间线
def fig1_timeline():
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f5f5f5", ec="#444444", fs=8.5):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, text="", color="#444444", fs=7.5):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.035, text, ha="center",
                    fontsize=fs, color=color)

    box(0.01, 0.62, 0.21, 0.25,
        "Period 1\nsell new at $p_1$\n$Q_1 = 1-p_1$", fc="#eef3fa")
    box(0.30, 0.62, 0.21, 0.25,
        "Mandatory returns\nfraction $r$, full refund\n(units functionally intact)",
        fc="#fdf3e3")
    box(0.62, 0.80, 0.17, 0.17, "Salvage / destroy\nvalue $s$, harm $e$",
        fc="#fbe9e7", ec=C_DESTROY)
    box(0.62, 0.52, 0.17, 0.17, "Refurbish at $k$\nquality $\\delta$",
        fc="#e8f5e9", ec=C_REFURB)
    box(0.62, 0.06, 0.36, 0.28,
        "Period 2: fresh cohort\nsell new at $p$ and refurbished at $q$\n"
        "(vertical differentiation, self-selection)", fc="#eef3fa")
    box(0.01, 0.06, 0.50, 0.28,
        "Firm chooses $p_1$, disposition $x_r \\in [0, rQ_1]$, $(p, q)$\n"
        "anticipating the shadow value of returns\n"
        "$\\partial \\pi_2 / \\partial R = c\\delta - k - s - 2\\delta(1-\\delta)R$",
        fc="#f5f5f5")
    arrow(0.22, 0.745, 0.30, 0.745)
    arrow(0.51, 0.78, 0.62, 0.885, "keep out of market")
    arrow(0.51, 0.70, 0.62, 0.61, "re-enter market")
    arrow(0.705, 0.52, 0.74, 0.34)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig1_model")


# ------------------------------------------------------------------ fig2 处置地图（招牌）
def fig2_disposition_map():
    df = pd.read_csv(DATA / "e1_disposition_grid.csv")
    par = Params()
    cs = np.sort(df.c.unique())
    kss = np.sort(df.ks.unique())
    code = {"destroy_all": 0, "interior": 1, "refurb_all": 2}
    Z = df.pivot_table(index="ks", columns="c",
                       values="region", aggfunc="first").loc[kss, cs]
    Zn = np.vectorize(code.get)(Z.values)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(cs, kss, Zn, cmap=ListedColormap(["#f6c8c4", "#fde6c4", "#cdeacd"]),
                  shading="auto", rasterized=True)
    # 企业广延边际 ks = cδ
    ax.plot(cs, cs * par.delta, color="#222222", lw=2.0,
            label=r"firm boundary  $k+s = c\delta$")
    # 计划者边界 ks = cδ + e ⇒ 外部性带
    ax.plot(cs, cs * par.delta + par.e, color=C_PLANNER, lw=2.0, ls="--",
            label=r"planner boundary  $k+s = c\delta + e$")
    ax.fill_between(cs, cs * par.delta, cs * par.delta + par.e,
                    color=C_PLANNER, alpha=0.14,
                    label="externality band: firm destroys,\nplanner refurbishes")

    cats = [("Luxury leather\n(destroy all)", 0.06, 0.12, C_DESTROY, (10, 14)),
            ("Fast fashion\n(partial)", 0.16, 0.10, "#8a5a00", (12, -26)),
            ("Consumer electronics\n(refurbish all)", 0.45, 0.25, C_REFURB, (-40, 16))]
    for label, x, y, col, off in cats:
        ax.scatter([x], [y], s=70, color=col, zorder=5, edgecolor="white", lw=1.2)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=off,
                    fontsize=8, color=col, fontweight="bold")

    ax.text(0.045, 0.40, "DESTROY ALL", fontsize=10, color=C_DESTROY,
            fontweight="bold", rotation=0)
    ax.text(0.30, 0.135, "PARTIAL DESTRUCTION", fontsize=8.5, color="#8a5a00",
            fontweight="bold", rotation=24)
    ax.text(0.46, 0.04, "REFURBISH ALL\n(returns scarce)", fontsize=9,
            color=C_REFURB, fontweight="bold")
    ax.set_xlabel(r"marginal cost of the new good $c$   (low $c$ = high markup $\rightarrow$ left)")
    ax.set_ylabel(r"refurbishing cost + salvage value  $k+s$")
    ax.set_xlim(cs.min(), cs.max())
    ax.set_ylim(kss.min(), kss.max())
    ax.legend(loc="upper right", framealpha=0.95)
    ax.set_title(r"Disposition regions ($\delta=0.7$, $r=0.25$, $e=0.1$)")
    save(fig, "fig2_disposition_map")


# ------------------------------------------------------------------ fig3 两边际楔子
def fig3_two_margins():
    par = Params()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # (a) 翻新强度 vs k+s：企业 / 计划者 / 竞争（角点截断：边界 b ≥ 0、a ≤ 1）
    ax = axes[0]
    ks = np.linspace(0.0, 0.36, 300)
    cdelta = par.c * par.delta
    d_ = par.delta
    firm = np.maximum((cdelta - ks) / (2 * d_ * (1 - d_)), 0)
    aW = np.clip((par.c + par.e - ks) / (1 - d_), 0, 1)
    bW = np.clip((ks - par.e) / d_, 0, 1)
    planner = np.maximum(aW - bW, 0)
    aC = np.clip((par.c - ks) / (1 - d_), 0, 1)
    bC = np.clip(ks / d_, 0, 1)
    comp = np.maximum(aC - bC, 0)
    ax.plot(ks, planner, color=C_PLANNER, lw=2.2, label="planner ($e=0.1$)")
    ax.plot(ks, comp, color=C_REFURB, lw=2.0, ls="-.",
            label="competitive disposition = planner ($e=0$)")
    ax.plot(ks, firm, color=C_DESTROY, lw=2.2, label="monopolist")
    ax.axvline(cdelta, color="#222222", lw=1.0, ls=":")
    ax.axvline(cdelta + par.e, color=C_PLANNER, lw=1.0, ls=":")
    ax.fill_betweenx([0, planner.max()], cdelta, cdelta + par.e,
                     color=C_PLANNER, alpha=0.10)
    ax.annotate("externality band", (cdelta + par.e / 2, planner.max() * 0.84),
                ha="center", fontsize=8, color=C_PLANNER)
    ax.annotate("intensive margin:\nexact halving", (0.035, firm[40] * 1.45),
                fontsize=8, color=C_DESTROY)
    ax.set_xlabel(r"$k+s$")
    ax.set_ylabel(r"refurbished quantity $x_r$ (interior)")
    ax.set_title("(a) Two margins of the disposition wedge")
    ax.legend()

    # (b) 减半比的分布稳健性（E5）
    ax = axes[1]
    df = pd.read_csv(DATA / "e5_robustness.csv")
    names = {"uniform": "Uniform", "beta_2_2": "Beta(2,2)",
             "beta_2_5": "Beta(2,5)\n(bottom-heavy)", "beta_5_2": "Beta(5,2)\n(top-heavy)"}
    xs = np.arange(len(df))
    colors = [C_DESTROY if v < 1 else C_BAN for v in df.halving_ratio]
    ax.bar(xs, df.halving_ratio, color=colors, width=0.6, alpha=0.85)
    ax.axhline(1.0, color=C_PLANNER, lw=1.4, ls="--", label="planner intensity")
    ax.axhline(0.5, color="#222222", lw=1.0, ls=":", label="exact halving (uniform)")
    ax.set_xticks(xs, [names[n] for n in df.dist], fontsize=8)
    ax.set_ylabel(r"$x_r^{firm} / x_r^{planner}(e=0)$")
    ax.set_title("(b) Intensive distortion across type distributions")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig3_two_margins")


# ------------------------------------------------------------------ fig4 禁令比较静态
def fig4_ban_effects():
    df = pd.read_csv(DATA / "e3_anticipation.csv")
    lf = df[df.regime == "laissez"].set_index("r")
    bn = df[df.regime == "ban"].set_index("r")
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4))

    panels = [
        ("p1", r"period-1 price $p_1$", "(a) Anticipation effect on price"),
        ("Q1", r"period-1 quantity $Q_1$", "(b) Anticipation effect on quantity"),
        ("cs1", r"period-1 consumer surplus", "(c) Period-1 consumers lose"),
        ("cs2", r"period-2 consumer surplus", "(d) Period-2 consumers gain"),
    ]
    for ax, (col, ylab, title) in zip(axes.flat, panels):
        ax.plot(lf.index, lf[col], color=C_GRAY, lw=2.2, label="laissez-faire")
        ax.plot(bn.index, bn[col], color=C_BAN, lw=2.2, label="destruction ban")
        ax.set_xlabel(r"statutory return rate $r$")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    save(fig, "fig4_ban_effects")


# ------------------------------------------------------------------ fig5 福利门槛 e*
def fig5_welfare_threshold():
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    es_marks = []
    for k, col in [(0.08, C_REFURB), (0.10, C_PLANNER), (0.14, C_BAN), (0.18, C_DESTROY)]:
        par = Params(c=0.15, delta=0.7, k=k, s=0.05, r=0.2, e=0.0)
        e_grid = np.linspace(0, 0.35, 200)
        dw = [F["dW_ban"](*(par.c, par.delta, par.k, par.s, par.r, e)) for e in e_grid]
        ax.plot(e_grid, dw, color=col, lw=2.0, label=rf"$k={k:.2f}$")
        es = F["e_star"](*(par.c, par.delta, par.k, par.s, par.r, 0.0))
        es_marks.append((es, col))
    for es, col in es_marks:
        ax.scatter([es], [0], color=col, s=45, zorder=5, edgecolor="white", lw=1.0)
    ax.axhline(0, color="#222222", lw=1.0)
    ax.annotate(r"ban improves welfare $\Leftrightarrow e \geq e^*(k)$;"
                "\nmore costly refurbishing pushes $e^*$ up",
                (0.20, 0.0035), fontsize=8.5)
    ax.set_xlabel(r"environmental damage of destruction $e$")
    ax.set_ylabel(r"$\Delta W$ = welfare(ban) $-$ welfare(laissez-faire)")
    ax.set_title(r"The welfare threshold for a destruction ban  ($c=0.15$, $\delta=0.7$, $r=0.2$)")
    ax.legend(title="refurbishing cost")
    save(fig, "fig5_welfare_threshold")


# ------------------------------------------------------------------ fig6 工具选择地图
def fig6_instrument_map():
    df = pd.read_csv(DATA / "e2_instrument_grid.csv")
    ks_ = np.sort(df.k.unique())
    es_ = np.sort(df.e.unique())
    code = {"laissez": 0, "tax_only": 1, "either": 2}
    Z = df.pivot_table(index="e", columns="k", values="best",
                       aggfunc="first").loc[es_, ks_]
    Zn = np.vectorize(code.get)(Z.values)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1),
                             gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(ks_, es_, Zn, cmap=ListedColormap(["#dddddd", "#cdd9ea", "#d9c4e3"]),
                  shading="auto", rasterized=True)
    handles = [
        mpatches.Patch(fc="#dddddd", label="no intervention pays"),
        mpatches.Patch(fc="#cdd9ea", label="tax helps, ban backfires"),
        mpatches.Patch(fc="#d9c4e3", label="tax $=$ ban (both help)")]
    ax.set_xlabel(r"refurbishing cost $k$")
    ax.set_ylabel(r"environmental damage $e$")
    ax.set_title("(a) The regulatory map")
    ax.legend(handles=handles, loc="upper right", framealpha=0.95)

    ax = axes[1]
    sl = df[np.isclose(df.e, df.e.unique()[df.e.unique() > 0.099][0])]
    ax.plot(sl.k, sl.w_ban - sl.w_laissez, color=C_BAN, lw=2.4, label="ban")
    ax.plot(sl.k, sl.w_tax - sl.w_laissez, color=C_PLANNER, lw=1.6, label=r"tax $\tau=e$")
    ax.axhline(0, color="#222222", lw=1.0)
    ax.set_xlabel(r"refurbishing cost $k$")
    ax.set_ylabel(r"welfare gain over laissez-faire")
    ax.set_title("(b) Tax weakly dominates ban ($e=0.1$)")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig6_instrument_map")


# ------------------------------------------------------------------ fig7 气球挤压
def fig7_squeeze():
    df = pd.read_csv(DATA / "e4_squeeze.csv")
    lf = df[df.regime == "laissez"].set_index("f_cap")
    bn = df[df.regime == "ban"].set_index("f_cap")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7))

    ax = axes[0]
    ax.plot(lf.index, lf["returns"], color=C_GRAY, lw=2.0, label="laissez-faire")
    ax.plot(bn.index, bn["returns"], color=C_BAN, lw=2.0, label="ban")
    ax.set_xlabel("legal cap on restocking fee $\\bar f$")
    ax.set_ylabel("equilibrium return volume")
    ax.set_title("(a) Returns are squeezed under the ban")
    ax.legend()

    ax = axes[1]
    ax.plot(lf.index, lf["f"], color=C_GRAY, lw=2.0)
    ax.plot(bn.index, bn["f"], color=C_BAN, lw=2.0)
    ax.plot(lf.index, lf.index, color="#bbbbbb", lw=1.0, ls=":")
    ax.set_xlabel("legal cap on restocking fee $\\bar f$")
    ax.set_ylabel("chosen restocking fee $f^*$")
    ax.set_title("(b) Fee rides the legal cap, then separates")

    ax = axes[2]
    ax.plot(lf.index, lf["refund"], color=C_GRAY, lw=2.0)
    ax.plot(bn.index, bn["refund"], color=C_BAN, lw=2.0)
    ax.set_xlabel("legal cap on restocking fee $\\bar f$")
    ax.set_ylabel("refund value $p_1 - f$")
    ax.set_title("(c) The return option is devalued")
    fig.tight_layout()
    save(fig, "fig7_squeeze")


def main():
    print("figures:")
    fig1_timeline()
    fig2_disposition_map()
    fig3_two_margins()
    fig4_ban_effects()
    fig5_welfare_threshold()
    fig6_instrument_map()
    fig7_squeeze()


if __name__ == "__main__":
    main()
