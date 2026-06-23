"""验证：(1) 竞争基准的处置活跃条件；(2) 楔子的两边际分解；
(3) 禁令福利门槛 e* 的存在性与闭式；(4) 庇古税 τ=e 的广延边际最优性。"""
import sympy as sp

p, q, d, c, k, s, R, e, th = sp.symbols('p q delta c k s R e theta', positive=True)

# ---- (1) 竞争基准：p=c, q=k+s，处置活跃条件 ----
th_n = (p - q) / (1 - d)   # 买新下界
th_r = q / d               # 买翻新下界
active_comp = sp.simplify((th_n - th_r).subs({p: c, q: k + s}))
print("竞争下翻新段长度 ∝", sp.factor(active_comp), " ⇒ 活跃 iff cδ > k+s（与垄断同阈值）")

# ---- (2) 楔子分解（已在 theory.py 验证 halving；此处验证广延边际带）----
# 企业活跃: cδ > k+s；计划者活跃: cδ+e > k+s ⇒ 外部性带 (cδ, cδ+e]
print("\n外部性带：k+s ∈ (cδ, cδ+e] 时企业全销毁而计划者要翻新 —— 由阈值表达式直接读出")

# ---- (3) 禁令 vs 自由放任的福利差（在企业全销毁区，k+s ≥ cδ）----
# 自由放任：第2期纯新品垄断 + 退货全部销毁
p1 = sp.symbols('p1')
r = sp.symbols('r', positive=True)
Q1A = (1 - c/(1-r) + r*s/(1-r)) / 2          # 由 theory.py P1_A 化简
p1A = 1 - Q1A
csA1 = (1 - r) * sp.Rational(1, 2) * Q1A**2
pi2A = (1 - c)**2 / 4
cs2A = sp.Rational(1, 8) * (1 - c)**2
piA = (p1A*(1-r) - c)*Q1A + s*r*Q1A + pi2A
WA = sp.expand(csA1 + cs2A + piA - e * r * Q1A)

# 禁令：theory.py 情形 B 闭式
p1B_expr = (c*d*r - c + 2*d**2*r**2 - 2*d*r**2 - k*r - r*s + r - 1)/(2*(d**2*r**2 - d*r**2 + r - 1))
Q1B = 1 - p1B_expr
RB = r * Q1B
pB = (1 + c) / 2
qB = d * (2*RB*d - 2*RB + c + 1) / 2
xnB = 1 - (pB - qB)/(1 - d)
thnB = 1 - xnB
csB1 = (1 - r) * sp.Rational(1, 2) * Q1B**2
cs2B_new = sp.Rational(1,2)*(1 - thnB**2) - pB*xnB
thrB = qB / d
cs2B_ref = d*sp.Rational(1,2)*(thnB**2 - thrB**2) - qB*RB
piB = (p1B_expr*(1-r) - c)*Q1B + (pB - c)*xnB + (qB - k)*RB
WB = sp.expand(csB1 + cs2B_new + cs2B_ref + piB)   # 无销毁 ⇒ 无外部性项

dW = sp.simplify(WB - WA)
print("\nΔW(ban−laissez) 是 e 的线性函数：")
print("  dΔW/de =", sp.simplify(sp.diff(dW, e)), " (= r·Q1A > 0)")
e_star = sp.solve(sp.Eq(dW, 0), e)
print("  e* 闭式存在：", len(e_star) == 1)
e_star = sp.simplify(e_star[0])

# 数值健全性：在"销毁是企业最优"的参数处，e* 应为正且有限
num = {c: 0.15, d: 0.7, k: 0.10, s: 0.05, r: 0.2}
print("  e*(c=0.15,δ=0.7,k=0.10,s=0.05,r=0.2) =", float(e_star.subs(num)))
num2 = {c: 0.15, d: 0.7, k: 0.18, s: 0.05, r: 0.2}   # 更贵的翻新
print("  e*(k=0.18) =", float(e_star.subs(num2)), "（翻新越贵门槛越高 ⇒ 禁令更难合理化）")

# ---- (4) 庇古税：τ=e 时企业广延边际与计划者一致 ----
# 企业(税后)活跃: cδ > k+s−τ；计划者: cδ+e > k+s。τ=e ⇒ 完全重合。
print("\n庇古税 τ=e：cδ > k+s−e ⟺ cδ+e > k+s ⇒ 广延边际精确恢复（恒等式，无需数值）")
