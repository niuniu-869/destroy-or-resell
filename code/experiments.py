#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验套件：全部结果落盘 data/*.csv。

E1 处置地图：(c, k+s) 平面上的企业处置区 + 计划者边界（外部性带）
E2 工具选择地图：(k, e) 平面上 laissez/ban/tax 的最优工具与福利
E3 预期反馈：退货率 r 扫描下 禁令 vs 自由放任 的一期价格/产量/CS
E4 气球挤压：费率上限扫描下内生退货均衡（laissez vs ban）
E5 稳健性：θ~Beta 非均匀分布的数值再解（广延阈值 / 减半比 / p2 不变性）
E6 校准示意：三个风格化品类的参数与模型预测
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

from theory import (DATA, Params, F, F_SHADOW, refurb_active, solve_regime,
                    solve_endogenous_returns, _tuple)

RNG_GRID = 120


# ---------------------------------------------------------------- E1 处置地图
def e1_disposition_map():
    rows = []
    par0 = Params(r=0.25)   # 地图用更高退货率让 interior 区可见（校准品类 r≈0.1–0.28）
    for c in np.linspace(0.02, 0.6, RNG_GRID):
        for ks in np.linspace(0.005, 0.45, RNG_GRID):
            k = ks - par0.s if ks > par0.s else ks * 0.5   # 分解不影响区域（阈值只看 k+s）
            s = ks - k
            par = Params(c=c, delta=par0.delta, k=k, s=s, r=par0.r, e=par0.e)
            v = _tuple(par)
            if not refurb_active(par):
                region = "destroy_all"
            else:
                xr_int, Q1a = F["xr_int"](*v), F["Q1_A"](*v)
                region = "interior" if xr_int <= par.r * Q1a else "refurb_all"
            planner_active = c * par.delta + par.e > ks
            rows.append(dict(c=c, ks=ks, region=region,
                             planner_active=planner_active,
                             externality_band=(region == "destroy_all" and planner_active)))
    pd.DataFrame(rows).to_csv(DATA / "e1_disposition_grid.csv", index=False)
    print("E1 done")


# ---------------------------------------------------------------- E2 工具地图
def e2_instrument_map():
    rows = []
    for k in np.linspace(0.02, 0.40, 60):
        for e in np.linspace(0.0, 0.30, 60):
            par = Params(c=0.15, delta=0.7, k=k, s=0.05, r=0.2, e=e)
            lf = solve_regime(par, "laissez")
            bn = solve_regime(par, "ban")
            tx = solve_regime(par, "tax", tau=e)
            wl, wb, wt = lf["welfare"], bn["welfare"], tx["welfare"]
            # 三区分类（tax ≥ ban 全空间成立，经网格验证）：
            #   laissez    — 干预无利可图（tax ≤ laissez）
            #   tax_only   — 税改善而禁令反噬（tax > laissez ≥ ban）
            #   either     — 税禁等价且都改善（ban ≥ laissez）
            if wt <= wl + 1e-12:
                region = "laissez"
            elif wb < wl - 1e-12:
                region = "tax_only"
            else:
                region = "either"
            rows.append(dict(k=k, e=e, w_laissez=wl, w_ban=wb, w_tax=wt,
                             best=region,
                             destroyed_lf=lf["destroyed"], xr_lf=lf["xr"]))
    pd.DataFrame(rows).to_csv(DATA / "e2_instrument_grid.csv", index=False)
    print("E2 done")


# ---------------------------------------------------------------- E3 预期反馈
def e3_anticipation():
    rows = []
    for r in np.linspace(0.02, 0.45, 80):
        par = Params(c=0.15, delta=0.7, k=0.10, s=0.05, r=r, e=0.1)
        for regime in ("laissez", "ban"):
            out = solve_regime(par, regime)
            out["r"] = r
            rows.append(out)
    pd.DataFrame(rows).to_csv(DATA / "e3_anticipation.csv", index=False)
    print("E3 done")


# ---------------------------------------------------------------- E4 气球挤压
def e4_balloon_squeeze():
    par = Params(c=0.15, delta=0.7, k=0.12, s=0.03, r=0.2, e=0.1)
    rows = []
    for f_cap in np.linspace(0.0, 0.5, 26):
        for regime in ("laissez", "ban"):
            out = solve_endogenous_returns(par, gamma=0.35, rho=0.25,
                                           f_cap=f_cap, regime=regime)
            out["f_cap"] = f_cap
            out["refund"] = out["p1"] - out["f"]
            rows.append(out)
    pd.DataFrame(rows).to_csv(DATA / "e4_squeeze.csv", index=False)
    print("E4 done")


# ---------------------------------------------------------------- E5 稳健性
def _solve_p2_general(Fcdf, c, d, k, s, R=None):
    """一般分布下第 2 期数值解。R=None ⇒ 无配额（内点）；否则 x_r ≤ R。"""
    def neg(z):
        p, q = z
        tn = (p - q) / (1 - d)
        tr = q / d
        if not (0 < tr < tn < 1):
            return 1e6
        xn = 1 - Fcdf(tn)
        xr = Fcdf(tn) - Fcdf(tr)
        if R is not None and xr > R:
            return 1e6
        return -((p - c) * xn + (q - k - s) * xr)

    best = None
    for p0 in np.linspace(c + 0.1, 0.9, 6):
        for q0 in np.linspace(0.05, d * 0.9, 6):
            res = minimize(neg, [p0, q0], method="Nelder-Mead",
                           options=dict(xatol=1e-7, fatol=1e-10, maxiter=3000))
            if best is None or res.fun < best.fun:
                best = res
    p, q = best.x
    tn, tr = (p - q) / (1 - d), q / d
    xr = Fcdf(tn) - Fcdf(tr)
    # 与"只卖新品"比较（处置=残值），决定是否真的活跃
    def neg_new(p):
        return -((p[0] - c) * (1 - Fcdf(p[0])))
    bn = min((minimize(neg_new, [x0], method="Nelder-Mead") for x0 in (0.4, 0.6, 0.8)),
             key=lambda r_: r_.fun)
    if -best.fun <= -bn.fun + 1e-12:
        return dict(active=False, p=float(bn.x[0]), q=np.nan, xr=0.0, pi=-bn.fun)
    return dict(active=xr > 1e-6, p=float(p), q=float(q), xr=float(xr), pi=-best.fun)


def _solve_planner_general(Fcdf, Fpdf, c, d, k, s, e):
    """计划者内点（无配额）：选边界 a(新), b(翻新)。"""
    from scipy.integrate import quad

    def neg(z):
        a, b = z
        if not (0 < b < a < 1):
            return 1e6
        Ev_new = quad(lambda t: t * Fpdf(t), a, 1)[0]
        Ev_ref = quad(lambda t: t * Fpdf(t), b, a)[0]
        xn = 1 - Fcdf(a)
        xr = Fcdf(a) - Fcdf(b)
        return -(Ev_new - c * xn + d * Ev_ref - (k + s - e) * xr)

    best = None
    for a0 in (0.3, 0.5, 0.7):
        for b0 in (0.1, 0.25, 0.4):
            if b0 < a0:
                res = minimize(neg, [a0, b0], method="Nelder-Mead",
                               options=dict(xatol=1e-7, fatol=1e-10, maxiter=3000))
                if best is None or res.fun < best.fun:
                    best = res
    a, b = best.x
    return dict(xr=float(Fcdf(a) - Fcdf(b)))


def e5_robustness():
    rows = []
    par = Params()
    shapes = [("uniform", None), ("beta_2_2", (2, 2)), ("beta_2_5", (2, 5)),
              ("beta_5_2", (5, 2))]
    for name, ab in shapes:
        if ab is None:
            Fcdf = lambda t: np.clip(t, 0, 1)
            Fpdf = lambda t: 1.0
        else:
            a_, b_ = ab
            Fcdf = lambda t, a_=a_, b_=b_: beta_dist.cdf(t, a_, b_)
            Fpdf = lambda t, a_=a_, b_=b_: beta_dist.pdf(t, a_, b_)
        # (i) 集约减半比（内点，无配额）
        firm = _solve_p2_general(Fcdf, par.c, par.delta, par.k, par.s)
        plan = _solve_planner_general(Fcdf, Fpdf, par.c, par.delta, par.k, par.s, e=0.0)
        ratio = firm["xr"] / plan["xr"] if plan["xr"] > 1e-9 else np.nan
        # (ii) 广延阈值偏移：找让企业 xr→0 的 k+s 临界（二分），对比 cδ
        lo, hi = 0.01, par.c * 1.2
        for _ in range(40):
            mid = (lo + hi) / 2
            f_ = _solve_p2_general(Fcdf, par.c, par.delta, mid - par.s, par.s)
            if f_["active"] and f_["xr"] > 1e-4:
                lo = mid
            else:
                hi = mid
        ks_crit = (lo + hi) / 2
        # (iii) 禁令下 p2 是否仍不变（配额 R 强制清仓 vs 内点的新品价之差）
        R_force = 0.10
        forced = _solve_p2_general(Fcdf, par.c, par.delta, par.k, par.s, R=None)
        # 用拉格朗日近似：直接解配额绑定问题
        def neg_b(z):
            p = z[0]
            # 给定 p 与清仓量 R_force，q 由 Fcdf(tn)−Fcdf(tr)=R 隐式决定（数值反解）
            from scipy.optimize import brentq
            def gap(q):
                tn = np.clip((p - q) / (1 - par.delta), 0.0, 1.0)
                tr = np.clip(q / par.delta, 0.0, 1.0)
                return (Fcdf(tn) - Fcdf(max(tr, min(tn, tr)))) - R_force \
                    if tn > tr else -R_force
            try:
                q = brentq(gap, 1e-4, par.delta - 1e-4)
            except ValueError:
                return 1e6
            tn = (p - q) / (1 - par.delta)
            xn = 1 - Fcdf(tn)
            return -((p - par.c) * xn + (q - par.k - par.s) * R_force)
        bestb = min((minimize(neg_b, [x0], method="Nelder-Mead",
                              options=dict(maxiter=2000)) for x0 in (0.5, 0.65, 0.8)),
                    key=lambda r_: r_.fun)
        p2_shift = float(bestb.x[0]) - forced["p"]
        rows.append(dict(dist=name, halving_ratio=ratio,
                         ks_critical=ks_crit, cdelta=par.c * par.delta,
                         p2_shift_under_quota=p2_shift))
        print(f"  E5 {name}: halving={ratio:.3f}, ks_crit={ks_crit:.4f} "
              f"(cδ={par.c*par.delta:.4f}), p2_shift={p2_shift:+.4f}")
    pd.DataFrame(rows).to_csv(DATA / "e5_robustness.csv", index=False)
    print("E5 done")


# ---------------------------------------------------------------- E6 校准示意
def e6_calibration():
    cats = [
        dict(name="luxury_leather", c=0.06, delta=0.60, k=0.10, s=0.02, r=0.08, e=0.05,
             reality="Burberry/Richemont destroy returns & buybacks"),
        dict(name="fast_fashion", c=0.16, delta=0.78, k=0.08, s=0.02, r=0.28, e=0.09,
             reality="mixed: restock majority, landfill share documented (JRC)"),
        dict(name="consumer_electronics", c=0.45, delta=0.80, k=0.10, s=0.15, r=0.10, e=0.12,
             reality="Apple/Dell certified refurbished programs"),
    ]
    rows = []
    for cat in cats:
        par = Params(c=cat["c"], delta=cat["delta"], k=cat["k"], s=cat["s"],
                     r=cat["r"], e=cat["e"])
        out = solve_regime(par, "laissez")
        share_destroyed = out["destroyed"] / out["returns"] if out["returns"] > 0 else np.nan
        es = float(F["e_star"](*_tuple(par))) if not refurb_active(par) else np.nan
        rows.append(dict(**cat, cdelta=par.c * par.delta, ks=par.k + par.s,
                         predicted=("destroy_all" if not refurb_active(par) else
                                    ("interior" if out["destroyed"] > 1e-9 else "refurb_all")),
                         share_destroyed=share_destroyed, e_star=es,
                         ban_welfare_gain=solve_regime(par, "ban")["welfare"] - out["welfare"]))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "e6_calibration.csv", index=False)
    print("E6 done")
    print(df[["name", "cdelta", "ks", "predicted", "share_destroyed",
              "ban_welfare_gain"]].to_string(index=False))


# ---------------------------------------------------------------- E7 占优网格
def e7_dominance_grid():
    """税 vs 禁令的六维弱占优网格（论文 Numerical Result 1 的复现源）。

    12(c)×3(δ)×14(k)×3(s)×3(r)×3(e) = 13,608 组参数；剔除域守卫标记的不可行点
    （A1：正产量、非负销量、阈值内点），逐点解 ban 与 tax(τ=e) 均衡。"""
    rows = []
    for c in np.linspace(0.08, 0.5, 12):
        for d in (0.5, 0.7, 0.85):
            for k in np.linspace(0.02, 0.4, 14):
                for s in (0.001, 0.05, 0.12):
                    for r in (0.1, 0.25, 0.4):
                        for e in (0.05, 0.15, 0.3):
                            par = Params(c=c, delta=d, k=k, s=s, r=r, e=e)
                            try:
                                bn = solve_regime(par, "ban")
                                tx = solve_regime(par, "tax", tau=e)
                            except Exception:
                                continue
                            rows.append(dict(
                                c=c, delta=d, k=k, s=s, r=r, e=e,
                                feasible=bn["feasible"] and tx["feasible"],
                                gap=bn["welfare"] - tx["welfare"],
                                tie=abs(bn["welfare"] - tx["welfare"]) < 1e-10,
                                tax_full_clearance=tx["destroyed"] < 1e-10))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "e7_dominance_grid.csv", index=False)
    feas = df[df.feasible]
    summary = dict(
        total=len(df), feasible=int(len(feas)),
        max_gap=float(feas.gap.max()), violations=int((feas.gap > 1e-9).sum()),
        ties=int(feas.tie.sum()),
        ties_with_full_clearance=int((feas.tie & feas.tax_full_clearance).sum()))
    pd.Series(summary).to_csv(DATA / "e7_summary.csv")
    print(f"E7 done: {summary}")
    assert summary["violations"] == 0, "weak dominance violated!"
    return summary


def main():
    e1_disposition_map()
    e2_instrument_map()
    e3_anticipation()
    e4_balloon_squeeze()
    e5_robustness()
    e6_calibration()
    e7_dominance_grid()


if __name__ == "__main__":
    main()
