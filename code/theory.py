#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Destroy or Resell —— 理论层：闭式解推导、命题断言、论文数字导出。

模型（基准）：
  两期垄断。每期新鲜单位质量消费者 θ~U[0,1]，新品质量 1（边际成本 c），翻新品质量 δ∈(0,1)。
  第 1 期只卖新品（价 p1），Q1 = 1−p1；法定无理由退货：比例 r 退货、全额退款，退货品功能完好。
  第 2 期同时定价新品 p、翻新品 q（纵向差异化自选择），翻新成本 k/件；
  不翻新的退货按残值 s≥0 处置（销毁/场外清算），每件销毁外部性 e≥0。
  企业选翻新量 x_r∈[0, r·Q1]。SPE 倒推。W = CS1 + CS2 + π + 税收 − e·销毁量。

命题（全部在 verify() 中数值断言）：
  P1 处置规则：翻新活跃 iff cδ > k+s；x_r* = (cδ−k−s)/(2δ(1−δ))（内点）
  P2 两边际楔子：广延边际阈值在垄断/竞争/计划者(e=0)间重合；
     集约边际：x_r^firm = x_r^planner(e=0)/2 = x_r^comp/2（精确减半）
  P3 禁令均衡：q↓、p2 不变、CS2↑；退货影子价值转负 ⇒ p1↑、Q1↓、CS1↓；
     ΔW(ban−laissez) 对 e 线性 ⇒ 唯一门槛 e*（闭式），∂e*/∂k > 0
  P4 工具比较：销毁税 τ=e 精确恢复广延边际；禁令在 k+s−cδ > e 区强制社会性浪费翻新；
     两工具都不触及集约减半
  P5 内生退货（扩展）：错配价值 γθ、退货费 f ⇒ 退货量 ∂R/∂f<0（解析）；
     禁令降低退货品影子价值 ⇒ f*（或 p1）上移，退货被挤压（数值联合最优）
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# ============================================================================
# 1. 符号推导（模块导入时执行一次；全部闭式）
# ============================================================================
_p, _q, _d, _c, _k, _s, _R = sp.symbols('p q delta c k s R', positive=True)
_p1, _r, _e, _th, _tau = sp.symbols('p1 r e theta tau', positive=True)

# ---- 第 2 期需求（自选择边界）----
_xn = 1 - (_p - _q) / (1 - _d)          # 新品
_xr = (_p - _q) / (1 - _d) - _q / _d    # 翻新

# ---- (i) 内点（约束不绑定；卖翻新的机会成本是残值 s）----
_pi2 = (_p - _c) * _xn + (_q - _k - _s) * _xr
_sol_int = sp.solve([sp.diff(_pi2, _p), sp.diff(_pi2, _q)], [_p, _q], dict=True)[0]
P2_INT = sp.simplify(_sol_int[_p])                  # (1+c)/2
Q2_INT = sp.simplify(_sol_int[_q])                  # (δ+k+s)/2
XR_INT = sp.simplify(_xr.subs(_sol_int))            # (cδ−k−s)/(2δ(1−δ))
XN_INT = sp.simplify(_xn.subs(_sol_int))
PI2_INT = sp.simplify(_pi2.subs(_sol_int))

# ---- (ii) 配额绑定 x_r = R（禁令 / 自愿角点共用）----
_q_clear = sp.solve(sp.Eq(_xr, _R), _q)[0]
_pi2_b = (_p - _c) * _xn.subs(_q, _q_clear) + (_q_clear - _k - _s) * _R
_p_b = sp.solve(sp.diff(_pi2_b, _p), _p)[0]
P2_BIND = sp.simplify(_p_b)                          # = (1+c)/2，与 R 无关（均匀分布不变性）
Q2_BIND = sp.simplify(_q_clear.subs(_p, _p_b))
PI2_BIND = sp.simplify(_pi2_b.subs(_p, _p_b))
SHADOW = sp.expand(sp.diff(PI2_BIND, _R))            # cδ−k−s−2δ(1−δ)R

# ---- 第 1 期 ----
_Q1 = 1 - _p1
# 情形 A：处置内点/全销毁——每件退货边际价值 = s
_piA = (_p1 * (1 - _r) - _c) * _Q1 + _s * _r * _Q1 + PI2_INT
P1_A = sp.simplify(sp.solve(sp.diff(_piA, _p1), _p1)[0])
Q1_A = sp.simplify(1 - P1_A)
# 情形 B（自愿角点）：全量翻新 x_r = rQ1，但销毁选项仍在 ⇒ 真实 π2 = PI2_BIND + s·R
# （PI2_BIND 按机会成本 k+s 计翻新，须把保留的残值项 s·R 加回）
_piB = (_p1 * (1 - _r) - _c) * _Q1 + PI2_BIND.subs(_R, _r * _Q1) + _s * _r * _Q1
P1_B = sp.simplify(sp.solve(sp.diff(_piB, _p1), _p1)[0])
Q1_B = sp.simplify(1 - P1_B)
# 禁令：销毁选项被剥夺 ⇒ 真实 π2 = (p−c)xn + (q−k)R = PI2_BIND + s·R，
# 形式上与自愿角点相同（s·R 在两者中都还原），故 p1 同式；
# 区别仅在于禁令在 λ(R)<0 时也强制执行。
P1_BAN_EXPR, Q1_BAN_EXPR = P1_B, Q1_B
# 情形 A'（全销毁，第 2 期纯新品垄断）
_piA0 = (_p1 * (1 - _r) - _c) * _Q1 + _s * _r * _Q1 + (1 - _c) ** 2 / 4
P1_A0 = sp.simplify(sp.solve(sp.diff(_piA0, _p1), _p1)[0])   # 与 P1_A 相同（PI2_INT 不含 p1）

# ---- 计划者（第一最优分配+处置；销毁外部性 e）----
_a, _b = sp.symbols('a b', positive=True)
_W2 = (sp.integrate(_th, (_th, _a, 1)) - _c * (1 - _a)
       + _d * sp.integrate(_th, (_th, _b, _a)) - _k * (_a - _b)
       + (_s - _e) * (_R - (_a - _b)))
_solW = sp.solve([sp.diff(_W2, _a), sp.diff(_W2, _b)], [_a, _b], dict=True)[0]
XR_W = sp.simplify((_a - _b).subs(_solW))            # (cδ+e−k−s)/(δ(1−δ))

# ---- 竞争处置基准（p=c, q=k+s）----
XR_COMP = sp.simplify((_xr).subs({_p: _c, _q: _k + _s}))   # (cδ−k−s)/(δ(1−δ))

# ---- 禁令福利门槛 e*（在企业销毁区与禁令均衡比较，对 e 解线性方程）----
def _welfare_symbolic():
    # 自由放任（全销毁）：第 2 期纯新品垄断
    q1a = 1 - P1_A
    cs1a = (1 - _r) * sp.Rational(1, 2) * q1a ** 2
    pi_a = (P1_A * (1 - _r) - _c) * q1a + _s * _r * q1a + (1 - _c) ** 2 / 4
    cs2a = sp.Rational(1, 8) * (1 - _c) ** 2
    WA = cs1a + cs2a + pi_a - _e * _r * q1a
    # 禁令（情形 B 闭式）
    q1b = 1 - P1_B
    Rb = _r * q1b
    pb = (1 + _c) / 2
    qb = Q2_BIND.subs(_R, Rb)
    xnb = 1 - (pb - qb) / (1 - _d)
    thnb = 1 - xnb
    thrb = qb / _d
    cs1b = (1 - _r) * sp.Rational(1, 2) * q1b ** 2
    cs2b = (sp.Rational(1, 2) * (1 - thnb ** 2) - pb * xnb
            + _d * sp.Rational(1, 2) * (thnb ** 2 - thrb ** 2) - qb * Rb)
    pib = (P1_B * (1 - _r) - _c) * q1b + (pb - _c) * xnb + (qb - _k) * Rb
    WB = cs1b + cs2b + pib
    dW = sp.simplify(WB - WA)
    e_star = sp.simplify(sp.solve(sp.Eq(dW, 0), _e)[0])
    return dW, e_star

DW_BAN, E_STAR = _welfare_symbolic()

# ============================================================================
# 2. 数值层
# ============================================================================
@dataclass(frozen=True)
class Params:
    c: float = 0.30
    delta: float = 0.70
    k: float = 0.08
    s: float = 0.05
    r: float = 0.15
    e: float = 0.10


_PAR = (_c, _d, _k, _s, _r, _e)

def _fn(expr):
    return sp.lambdify(_PAR, expr, "numpy")

F = {
    "p2_int": _fn(P2_INT), "q2_int": _fn(Q2_INT),
    "xr_int": _fn(XR_INT), "xn_int": _fn(XN_INT),
    "p1_A": _fn(P1_A), "Q1_A": _fn(Q1_A),
    "p1_B": _fn(P1_B), "Q1_B": _fn(Q1_B),
    "xr_W": _fn(XR_W), "xr_comp": _fn(XR_COMP),
    "e_star": _fn(E_STAR), "dW_ban": _fn(DW_BAN),
}
F_Q2_BIND = sp.lambdify((_R,) + _PAR, Q2_BIND, "numpy")
F_SHADOW = sp.lambdify((_R,) + _PAR, SHADOW, "numpy")
F_PI2_BIND = sp.lambdify((_R,) + _PAR, PI2_BIND, "numpy")


def _tuple(par: Params):
    return (par.c, par.delta, par.k, par.s, par.r, par.e)


def refurb_active(par: Params) -> bool:
    """P1 阈值：cδ > k+s。"""
    return par.c * par.delta > par.k + par.s


def solve_regime(par: Params, regime: str, tau: float = 0.0) -> dict:
    """求解制度均衡。regime ∈ {laissez, ban, tax}。tax 时残值变 s−τ，税收计入福利。"""
    if regime == "tax":
        out = solve_regime(replace(par, s=par.s - tau), "laissez")
        out["welfare"] += tau * out["destroyed"]          # 税收 = 转移支付
        out["regime"] = "tax"
        out["tau"] = tau
        return out

    v = _tuple(par)
    if regime == "laissez":
        if not refurb_active(par):
            p1, Q1 = F["p1_A"](*v), F["Q1_A"](*v)
            p2, q2, xr = (1 + par.c) / 2, np.nan, 0.0
            xn = (1 - par.c) / 2
            destroyed = par.r * Q1
        else:
            xr_int, Q1_a = F["xr_int"](*v), F["Q1_A"](*v)
            if xr_int <= par.r * Q1_a:                    # 内点：翻新部分、销毁其余
                p1, Q1 = F["p1_A"](*v), Q1_a
                p2, q2 = F["p2_int"](*v), F["q2_int"](*v)
                xr, xn = xr_int, F["xn_int"](*v)
                destroyed = par.r * Q1 - xr
            else:                                          # 自愿角点：全量翻新
                p1, Q1 = F["p1_B"](*v), F["Q1_B"](*v)
                R = par.r * Q1
                p2, q2 = (1 + par.c) / 2, F_Q2_BIND(R, *v)
                xr, xn = R, 1 - ((1 + par.c) / 2 - F_Q2_BIND(R, *v)) / (1 - par.delta)
                destroyed = 0.0
    elif regime == "ban":
        p1, Q1 = F["p1_B"](*v), F["Q1_B"](*v)
        R = par.r * Q1
        p2, q2 = (1 + par.c) / 2, F_Q2_BIND(R, *v)
        xr, xn = R, 1 - ((1 + par.c) / 2 - F_Q2_BIND(R, *v)) / (1 - par.delta)
        destroyed = 0.0
    else:
        raise ValueError(regime)

    cs1 = (1 - par.r) * 0.5 * (1 - p1) ** 2
    th_n = 1 - xn
    cs2 = 0.5 * (1 - th_n ** 2) - p2 * xn
    if xr > 1e-12:
        th_r = q2 / par.delta
        cs2 += par.delta * 0.5 * (th_n ** 2 - th_r ** 2) - q2 * xr
    profit = ((p1 * (1 - par.r) - par.c) * Q1 + par.s * destroyed
              + (p2 - par.c) * xn + ((q2 - par.k) * xr if xr > 1e-12 else 0.0))
    env = par.e * destroyed
    w = cs1 + cs2 + profit - env
    # 内点域守卫（假设 A1）：闭式解只在 Q1>0、x_n≥0、x_r≥0、阈值落 (0,1) 内有效
    feasible = (Q1 > 1e-10 and xn >= -1e-10 and xr >= -1e-10
                and 0.0 < p1 < 1.0 and (xr <= 1e-12 or 0.0 < q2 / par.delta < 1.0))
    return dict(regime=regime, p1=float(p1), Q1=float(Q1), p2=float(p2),
                q2=float(q2) if xr > 1e-12 else float("nan"),
                xn=float(xn), xr=float(xr), destroyed=float(destroyed),
                returns=float(par.r * Q1), cs1=float(cs1), cs2=float(cs2),
                profit=float(profit), env=float(env), welfare=float(w),
                feasible=bool(feasible))


# ============================================================================
# 3. P5 扩展：内生退货（错配价值 γθ + 退货费 f），数值联合最优
# ============================================================================
def solve_endogenous_returns(par: Params, gamma: float, rho: float,
                             f_cap: float, regime: str) -> dict:
    """第 1 期消费者以概率 ρ 错配（保留价值 γθ）。退货 iff γθ < p1−f。
    企业选 (p1, f∈[0,f_cap]) 最大化两期利润；第 2 期处置按 regime。
    返回均衡与福利（错配保留者损失计入 CS）。"""
    v = _tuple(par)

    def negprofit(z):
        p1, f = z
        th_R = (p1 - f) / gamma if gamma > 1e-9 else np.inf
        th_hat = p1 + rho * f / (1 - rho)        # 退货型买家参与边界
        th_hat = min(max(th_hat, 0.0), 1.0)
        if th_R >= 1.0:                           # 所有错配者退货
            th_buy = th_hat
            ret = rho * (1 - th_buy)
        elif th_R <= th_hat:                      # 无人退货
            th_buy = p1 / (1 - rho + rho * gamma) if (1 - rho + rho * gamma) > 0 else 1.0
            ret = 0.0
        else:                                     # 内点
            th_buy = th_hat
            ret = rho * (th_R - th_buy)
        Q1 = max(1 - th_buy, 0.0)
        if Q1 <= 0:
            return 1e6
        pi1 = p1 * Q1 - c_ * Q1 - (p1 - f) * ret
        if regime == "ban":
            # π2_ban(R) = (p−c)x_n + (q−k)R = PI2_BIND(R) + s·R（代数恒等式）
            pi2 = F_PI2_BIND(max(ret, 1e-12), *v) + s_ * ret
        else:                                     # laissez：处置自由
            xr_int = F["xr_int"](*v)
            if not refurb_active(par):
                pi2 = (1 - c_) ** 2 / 4 + s_ * ret
            elif xr_int <= ret:
                pi2 = float(sp.lambdify(_PAR, PI2_INT)(*v)) + s_ * ret
            else:                                  # 自愿角点：全翻新但保留残值权
                pi2 = F_PI2_BIND(max(ret, 1e-12), *v) + s_ * ret
        return -(pi1 + pi2)

    c_, s_ = par.c, par.s
    # 嵌套确定性求解：外层 f 细网格，内层 p1 密网格 + 二次细化（目标分片光滑，
    # 平坦区的 2D 单纯形会抖动，嵌套网格不会）
    def best_p1(fv):
        grid = np.linspace(par.c + 0.005, 0.995, 400)
        vals = np.array([negprofit([pg, fv]) for pg in grid])
        i = int(vals.argmin())
        lo = grid[max(i - 1, 0)]
        hi = grid[min(i + 1, len(grid) - 1)]
        fine = np.linspace(lo, hi, 60)
        fvals = np.array([negprofit([pg, fv]) for pg in fine])
        j = int(fvals.argmin())
        return fine[j], fvals[j]

    f_grid = np.linspace(0.0, f_cap, 121) if f_cap > 1e-9 else np.array([0.0])
    p1, f, fun = None, None, np.inf
    for fv in f_grid:
        pv, val = best_p1(fv)
        if val < fun - 1e-12:
            p1, f, fun = pv, fv, val
    th_R = (p1 - f) / gamma if gamma > 1e-9 else np.inf
    th_hat = min(max(p1 + rho * f / (1 - rho), 0.0), 1.0)
    if th_R >= 1.0:
        ret = rho * (1 - th_hat)
    elif th_R <= th_hat:
        ret = 0.0
    else:
        ret = rho * (th_R - th_hat)
    return dict(regime=regime, p1=float(p1), f=float(f), Q1=float(1 - th_hat),
                returns=float(ret), profit=float(-fun))


# ============================================================================
# 3.5 独立约束验证：暴力数值优化完整两期问题，对照闭式制度求解器
#      （回应循环验证批评：不使用任何闭式解，箱式约束网格+局部细化）
# ============================================================================
def brute_force_profit(par: Params, regime: str, n: int = 160) -> float:
    """数值求解企业完整两期问题的最优利润（不调用任何闭式公式）。

    决策变量：p1 ∈ (0,1)；第 2 期 (p, q, xr)，xr ∈ [0, rQ1]（laissez 自由、
    ban 强制 xr = rQ1）。未翻新退货按 s 变现（ban 下无此项）。"""
    best = -np.inf
    for p1 in np.linspace(0.02, 0.98, n):
        Q1 = 1 - p1
        R = par.r * Q1
        base = (p1 * (1 - par.r) - par.c) * Q1
        # 第 2 期内层：对 (p, q) 网格化，xr 由需求与配额决定
        inner_best = -np.inf
        for p in np.linspace(par.c, 0.99, n):
            # 只卖新品（xr=0）的选项
            xn0 = max(1 - p, 0.0)
            v0 = (p - par.c) * xn0 + (par.s * R if regime != "ban" else -1e9)
            if v0 > inner_best:
                inner_best = v0
            for q in np.linspace(0.01, par.delta - 0.01, n // 2):
                tn = (p - q) / (1 - par.delta)
                tr = q / par.delta
                if not (0 < tr < tn < 1):
                    continue
                xr_dem = tn - tr
                if regime == "ban":
                    # 须清仓全部 R：要求需求 ≥ R；最优点在需求恰好 = R 处，
                    # 网格自然逼近清仓边界
                    if xr_dem < R - 1e-9:
                        continue
                    v = (p - par.c) * (1 - tn) + (q - par.k) * R
                else:
                    xr = min(xr_dem, R)
                    v = (p - par.c) * (1 - tn) + (q - par.k) * xr + par.s * (R - xr)
                if v > inner_best:
                    inner_best = v
        total = base + inner_best
        if total > best:
            best = total
    return float(best)


# ============================================================================
# 4. 命题断言套件
# ============================================================================
def verify() -> list[tuple]:
    checks: list[tuple] = []

    def chk(name, cond, detail=""):
        checks.append((name, bool(cond), detail))

    par = Params()
    v = _tuple(par)

    # --- P1 ---
    chk("P1_threshold", (par.c * par.delta > par.k + par.s) == (F["xr_int"](*v) > 0))
    eps = 1e-5
    chk("P1_markup_monotone",
        F["xr_int"](*v) > F["xr_int"](par.c - eps, *v[1:]),
        "c 越低（毛利越高）翻新越少")

    # --- P2 两边际 ---
    par0 = replace(par, e=0.0)
    v0 = _tuple(par0)
    chk("P2_halving_planner", abs(2 * F["xr_int"](*v0) - F["xr_W"](*v0)) < 1e-12)
    chk("P2_halving_comp", abs(2 * F["xr_int"](*v0) - F["xr_comp"](*v0)) < 1e-12)
    chk("P2_comp_equals_planner_e0", abs(F["xr_comp"](*v0) - F["xr_W"](*v0)) < 1e-12)
    # 广延边际带：k+s ∈ (cδ, cδ+e] 内企业销毁、计划者翻新
    par_band = replace(par, k=par.c * par.delta - par.s + 0.5 * par.e)
    vb = _tuple(par_band)
    chk("P2_externality_band", F["xr_int"](*vb) <= 0 < F["xr_W"](*vb))

    # --- P3 禁令 ---
    par_d = Params(c=0.15, delta=0.7, k=0.10, s=0.05, r=0.2, e=0.1)  # 销毁区
    lf, bn = solve_regime(par_d, "laissez"), solve_regime(par_d, "ban")
    chk("P3_ban_q_low", bn["q2"] < par_d.delta * (1 + par_d.c) / 2)
    chk("P3_ban_p2_invariant", abs(bn["p2"] - lf["p2"]) < 1e-12)
    chk("P3_ban_CS2_up", bn["cs2"] > lf["cs2"])
    chk("P3_ban_Q1_down", bn["Q1"] < lf["Q1"])
    chk("P3_ban_p1_up", bn["p1"] > lf["p1"])
    chk("P3_ban_CS1_down", bn["cs1"] < lf["cs1"])
    chk("P3_ban_profit_down", bn["profit"] < lf["profit"])
    # e* 闭式与数值一致；∂e*/∂k > 0
    es = F["e_star"](*_tuple(par_d))
    hi = solve_regime(replace(par_d, e=es * 1.01), "ban")["welfare"] - \
         solve_regime(replace(par_d, e=es * 1.01), "laissez")["welfare"]
    lo = solve_regime(replace(par_d, e=es * 0.99), "ban")["welfare"] - \
         solve_regime(replace(par_d, e=es * 0.99), "laissez")["welfare"]
    chk("P3_estar_threshold", hi > 0 > lo, f"e*={es:.4f}")
    chk("P3_estar_inc_k", F["e_star"](*_tuple(replace(par_d, k=par_d.k + 0.05))) > es)

    # --- P4 工具 ---
    tx = solve_regime(par_d, "tax", tau=par_d.e)
    chk("P4_pigou_margin",
        (tx["xr"] > 0) == (par_d.c * par_d.delta > par_d.k + par_d.s - par_d.e))
    # 禁令强制浪费区：k+s−cδ > e 时 tax 福利 ≥ ban 福利
    par_w = Params(c=0.10, delta=0.6, k=0.20, s=0.05, r=0.2, e=0.05)
    chk("P4_tax_dominates_ban_wasteful",
        solve_regime(par_w, "tax", tau=par_w.e)["welfare"]
        > solve_regime(par_w, "ban")["welfare"])
    # 集约减半不被任何工具修复（内点处置公式的代数恒等式）：
    # τ=e 时企业内点翻新量 = (cδ+e−k−s)/(2δ(1−δ)) = 真实计划者 xr_W 的一半
    vt = _tuple(replace(par_d, s=par_d.s - par_d.e))   # 企业税后视角
    chk("P4_halving_survives_tax",
        abs(2 * F["xr_int"](*vt) - F["xr_W"](*_tuple(par_d))) < 1e-12,
        "庇古税修复广延边际、保留集约减半")

    # --- P5 气球挤压：禁令贬值消费者退货期权 ---
    par5 = Params(c=0.15, delta=0.7, k=0.12, s=0.03, r=0.2, e=0.1)   # 销毁区
    # (a) 有法定费率上限：挤压通过退款价值 p1−f 下降实现
    lf5 = solve_endogenous_returns(par5, gamma=0.35, rho=0.25, f_cap=0.25, regime="laissez")
    bn5 = solve_endogenous_returns(par5, gamma=0.35, rho=0.25, f_cap=0.25, regime="ban")
    chk("P5_ban_squeezes_returns", bn5["returns"] < lf5["returns"] - 1e-6,
        f"returns {lf5['returns']:.4f} → {bn5['returns']:.4f}")
    chk("P5_ban_degrades_return_option",
        (bn5["f"] > lf5["f"] + 1e-6)
        or (bn5["p1"] - bn5["f"] < lf5["p1"] - lf5["f"] - 1e-6),
        f"refund {lf5['p1']-lf5['f']:.4f}→{bn5['p1']-bn5['f']:.4f}")
    # (b) 无费率上限：费率应（弱）上移
    lf5b = solve_endogenous_returns(par5, gamma=0.35, rho=0.25, f_cap=0.6, regime="laissez")
    bn5b = solve_endogenous_returns(par5, gamma=0.35, rho=0.25, f_cap=0.6, regime="ban")
    chk("P5_uncapped_fee_rises", bn5b["f"] >= lf5b["f"] - 1e-6,
        f"f {lf5b['f']:.4f}→{bn5b['f']:.4f}")

    # --- P4(iii) 条件化（审稿修订）：不翻转的庇古税降福利 iff re < 2A，
    #     A = (1−r)−c+r(s−e)；闭式 W_T−W_L = −re(2A−re)/(8(1−r)) ---
    def _noflip_dw(p_):
        lf_ = solve_regime(p_, "laissez")
        tx_ = solve_regime(p_, "tax", tau=p_.e)
        A_ = (1 - p_.r) - p_.c + p_.r * (p_.s - p_.e)
        formula = -p_.r * p_.e * (2 * A_ - p_.r * p_.e) / (8 * (1 - p_.r))
        return tx_["welfare"] - lf_["welfare"], formula

    par_nf = Params(c=0.30, delta=0.5, k=0.40, s=0.05, r=0.2, e=0.08)  # 不翻转、re<2A
    dw_nf, f_nf = _noflip_dw(par_nf)
    chk("P4iii_noflip_formula", abs(dw_nf - f_nf) < 1e-10,
        f"ΔW={dw_nf:.6f} vs 闭式 {f_nf:.6f}")
    chk("P4iii_noflip_tax_hurts_when_re_small", dw_nf < 0)
    par_ce = Params(c=0.5, delta=0.5, k=0.4, s=0.08, r=0.4, e=0.221)   # 审稿人反例 re>2A
    dw_ce, f_ce = _noflip_dw(par_ce)
    chk("P4iii_counterexample_tax_helps", dw_ce > 0 and abs(dw_ce - f_ce) < 1e-10,
        f"ΔW={dw_ce:+.6f}（re>2A 时不翻转的税反而升福利）")

    # --- 独立约束验证（回应循环验证批评）：暴力网格 vs 闭式制度求解器 ---
    bf_pts = [
        ("destroy", Params(c=0.15, delta=0.7, k=0.10, s=0.05, r=0.2, e=0.1), "laissez"),
        ("destroy_ban", Params(c=0.15, delta=0.7, k=0.10, s=0.05, r=0.2, e=0.1), "ban"),
        ("interior", Params(c=0.30, delta=0.7, k=0.06, s=0.02, r=0.30, e=0.1), "laissez"),
        ("corner", Params(c=0.30, delta=0.7, k=0.02, s=0.02, r=0.10, e=0.1), "laissez"),
    ]
    for name, p_, reg in bf_pts:
        closed = solve_regime(p_, reg)
        assert closed["feasible"], f"closed-form infeasible at {name}"
        pi_closed = closed["profit"]
        pi_bf = brute_force_profit(p_, reg)
        chk(f"independent_bruteforce_{name}",
            pi_bf <= pi_closed + 1e-4 and pi_bf >= pi_closed - 5e-3,
            f"closed={pi_closed:.5f}, brute={pi_bf:.5f}")

    # --- 域守卫：高 k 病态点应被标记不可行而非静默给出负产量 ---
    par_bad = Params(c=0.15, delta=0.7, k=4.0, s=0.05, r=0.2, e=0.1)
    chk("domain_guard_flags_infeasible", not solve_regime(par_bad, "ban")["feasible"])

    # --- 一致性 ---
    R_test = 0.05
    ng = (F_PI2_BIND(R_test + 1e-6, *v) - F_PI2_BIND(R_test - 1e-6, *v)) / 2e-6
    chk("shadow_consistent", abs(ng - F_SHADOW(R_test, *v)) < 1e-5)
    chk("dW_linear_in_e", abs(sp.diff(DW_BAN, _e, 2)) == 0)

    return checks


def export_numbers():
    """导出论文里要引用的关键数字。"""
    par_d = Params(c=0.15, delta=0.7, k=0.10, s=0.05, r=0.2, e=0.1)
    lf, bn = solve_regime(par_d, "laissez"), solve_regime(par_d, "ban")
    tx = solve_regime(par_d, "tax", tau=par_d.e)
    out = {
        "baseline_destroy": {"params": vars(par_d) if hasattr(par_d, '__dict__') else par_d.__dict__,
                             "laissez": lf, "ban": bn, "tax": tx,
                             "e_star": float(F["e_star"](*_tuple(par_d)))},
        "closed_forms": {
            "p2_int": str(P2_INT), "q2_int": str(Q2_INT), "xr_int": str(XR_INT),
            "xr_planner": str(XR_W), "xr_comp": str(XR_COMP),
            "shadow": str(SHADOW), "p1_A": str(P1_A), "p1_B": str(P1_B),
            "e_star": str(E_STAR),
        },
    }
    (DATA / "theory_numbers.json").write_text(json.dumps(out, indent=2, default=str))


def main():
    checks = verify()
    with open(DATA / "theory_checks.csv", "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["check", "passed", "detail"])
        w.writerows(checks)
    n = sum(ok for _, ok, _ in checks)
    print(f"theory checks: {n}/{len(checks)} passed")
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}  {detail}")
    export_numbers()
    if n < len(checks):
        raise SystemExit("THEORY CHECK FAILURE")


if __name__ == "__main__":
    main()
