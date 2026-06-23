"""新模型闭式解可行性验证（草稿）。

设定：
  消费者 θ ~ U[0,1]（每期新鲜单位质量人群）。新品质量 1，翻新品质量 δ∈(0,1)。
  第 1 期：只卖新品，价 p1，销量 Q1 = 1 - p1。比例 r 退货（全额退款），
           退货品功能完好，可翻新（成本 k）或残值处置/销毁（残值 s ≥ 0）。
  第 2 期：同时卖新品（价 p，边际成本 c）与翻新品（价 q，存量约束 x_r ≤ r*Q1）。
           消费者自选：买新 θ ≥ (p-q)/(1-δ)；买翻新 θ ∈ [q/δ, (p-q)/(1-δ))。

要验证：
  1) 第 2 期无约束最优 (p*, q*, x_r*) 闭式解
  2) 约束绑定时的影子价 λ 与边界
  3) 完整两期解（p1 内生预期处置价值）
  4) 计划者基准与楔子的符号
"""
import sympy as sp

theta, p, q, d, c, k, s, R = sp.symbols('theta p q delta c k s R', positive=True)
p1, r, e = sp.symbols('p1 r e', positive=True)

# ---------- 第 2 期：无约束双品垄断 ----------
x_n = 1 - (p - q) / (1 - d)            # 新品需求
x_r = (p - q) / (1 - d) - q / d        # 翻新需求
pi2 = (p - c) * x_n + (q - k - s) * x_r   # 卖一件翻新的机会成本是放弃残值 s

foc_p = sp.diff(pi2, p)
foc_q = sp.diff(pi2, q)
sol = sp.solve([foc_p, foc_q], [p, q], dict=True)[0]
p_star, q_star = sp.simplify(sol[p]), sp.simplify(sol[q])
print("p* =", p_star)
print("q* =", q_star)
xr_star = sp.simplify(x_r.subs(sol))
xn_star = sp.simplify(x_n.subs(sol))
print("x_n* =", xn_star)
print("x_r* =", xr_star)
print("x_r*>0 条件: ", sp.simplify(sp.factor(xr_star)))

# ---------- 约束绑定：x_r = R 时的最优定价与影子价 ----------
lam = sp.symbols('lambda')
q_b = sp.solve(sp.Eq(x_r, R), q)[0]          # 给定 p 与配额 R 时清仓价
pi2_b = (p - c) * x_n.subs(q, q_b) + (q_b - k - s) * R
p_b = sp.solve(sp.diff(pi2_b, p), p)[0]
print("\n绑定时 p(R) =", sp.simplify(p_b))
q_bb = sp.simplify(q_b.subs(p, p_b))
print("绑定时 q(R) =", q_bb)
# 影子价：dπ2/dR（含机会成本 s 之后的净影子价）
pi2_R = sp.simplify(pi2_b.subs(p, p_b))
shadow = sp.simplify(sp.diff(pi2_R, R))
print("净影子价 dπ2/dR =", sp.expand(shadow))

# ---------- 完整两期：firm 预期处置价值 ----------
# 情形 A（内点处置，约束不绑定）：每件退货品边际价值 = s
Q1 = 1 - p1
piA = (p1 * (1 - r) - c) * Q1 + s * r * Q1 + pi2.subs(sol)  # 第2期利润与 Q1 无关
p1A = sp.solve(sp.diff(piA, p1), p1)[0]
print("\n情形A p1* =", sp.simplify(p1A), " Q1* =", sp.simplify(1 - p1A))

# 情形 B（约束绑定 x_r = r*Q1）：处置价值=影子价，两期联动
piB = (p1 * (1 - r) - c) * Q1 + s * 0 + pi2_R.subs(R, r * Q1)
p1B = sp.solve(sp.diff(piB, p1), p1)
print("情形B p1* =", [sp.simplify(z) for z in p1B])

# ---------- 计划者（第 2 期处置，给定存量 R；销毁带外部性 e）----------
# 有效率分配：θ 高者用新品。计划者选边界 a(新品), b(翻新), 翻新量 min(a-b, R)
a, b = sp.symbols('a b', positive=True)
ref_used = a - b
W2 = sp.integrate(theta, (theta, a, 1)) - c * (1 - a) \
     + d * sp.integrate(theta, (theta, b, a)) - k * ref_used \
     + (s - e) * (R - ref_used)        # 未翻新的：残值 - 外部性
focs = [sp.diff(W2, a), sp.diff(W2, b)]
solW = sp.solve(focs, [a, b], dict=True)[0]
print("\n计划者（无约束内点）: a* =", solW[a], " b* =", solW[b])
ref_W = sp.simplify((a - b).subs(solW))
print("计划者翻新量（内点）=", ref_W)
print("企业翻新量          =", xr_star)
wedge = sp.simplify(ref_W - xr_star)
print("楔子（planner - firm）=", sp.factor(wedge))
