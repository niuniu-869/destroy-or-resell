"""独立复核 Model 3.0.docx 的全部代数推导。

原文设定：
  两期，租金需求 R_t = A - (市场存量)，P1 = R1 + R2, P2 = R2。
  退货率 r，退货发生在第 1 期销量上，退款 P1。
  Recycle: 退货品退出市场，残值收入 C*m*r*Q1。
  Resell : 退货品翻新成本 C*n*r*Q1，第 2 期回流市场（销量 Q2 + r*Q1，售价 P2=R2）。
"""
import sympy as sp

A, c, r, m, n, Q1, Q2 = sp.symbols('A c r m n Q1 Q2', positive=True)

print("=" * 70)
print("RECYCLE 分支")
print("=" * 70)
# 第 2 期市场存量 = Q1 + Q2 - r*Q1（退货品被回收，退出市场）
R1 = A - Q1
R2 = A - (Q1 + Q2 - r * Q1)
P1 = R1 + R2
pi1 = P1 * Q1 - c * Q1
pi2 = (R2 - c) * Q2 - P1 * r * Q1 + c * r * m * Q1

# 原文第 2 期 FOC（对 Q2）。注意：P1 含 R2，R2 含 Q2 ⇒ 退款项也依赖 Q2
d2 = sp.expand(sp.diff(pi2, Q2))
print("dπ2/dQ2 =", d2)
print("原文声称: A + 2*Q1*r - Q1 - 2*Q2 - C")
print("差异:", sp.simplify(d2 - (A + 2*Q1*r - Q1 - 2*Q2 - c)))

Q2_star = sp.solve(d2, Q2)[0]
print("Q2* =", sp.simplify(Q2_star))
print("原文声称: Q1*r - (A + Q1 - c)/2  即", sp.expand(Q1*r - (A + Q1 - c)/2))

total = sp.expand((pi1 + pi2).subs(Q2, Q2_star))
d1 = sp.expand(sp.diff(total, Q1))
Q1_star_recycle = sp.simplify(sp.solve(d1, Q1)[0])
print("Q1* (recycle) =", Q1_star_recycle)
print("原文声称: 2*(A*r - A - c*m*r + c*r)/(4*r - 5)")
pi_max1 = sp.simplify(total.subs(Q1, Q1_star_recycle))
print("π_max1 =", sp.factor(pi_max1))

print()
print("=" * 70)
print("RESELL 分支")
print("=" * 70)
R2s = A - (Q1 + Q2)          # 原文：翻新品回流后存量为 Q1+Q2？
P1s = (A - Q1) + R2s
pi1s = P1s * Q1 - c * Q1
pi2s = (R2s - c) * Q2 - P1s * r * Q1 - c * n * r * Q1 + R2s * r * Q1
d2s = sp.expand(sp.diff(pi2s, Q2))
print("dπ2/dQ2 =", d2s)
print("原文声称: A + 2*Q1*r - Q1 - 2*Q2 - C")
print("差异:", sp.simplify(d2s - (A + 2*Q1*r - Q1 - 2*Q2 - c)))
Q2s_star = sp.solve(d2s, Q2)[0]
print("Q2* =", sp.simplify(Q2s_star), "  原文: (A - Q1 - c)/2")

totals = sp.expand((pi1s + pi2s).subs(Q2, Q2s_star))
d1s = sp.expand(sp.diff(totals, Q1))
Q1_star_resell = sp.simplify(sp.solve(d1s, Q1)[0])
print("Q1* (resell) =", Q1_star_resell)
print("原文声称: 2*(A*r - A + c*n*r)/(4*r - 5)")
pi_max2 = sp.simplify(totals.subs(Q1, Q1_star_resell))
print("π_max2 =", sp.factor(pi_max2))

print()
print("=" * 70)
print("关键论断检验")
print("=" * 70)
diff_pi = sp.simplify(pi_max1 - pi_max2)
print("π_max1 - π_max2 =", sp.factor(diff_pi))
diff_at_mn1 = sp.simplify(diff_pi.subs(n, 1 - m))
print("在 m+n=1 处的利润差 =", sp.simplify(diff_at_mn1))

# 注意原文 Resell 存量的概念问题：
# 第 2 期实际卖出 Q2 + r*Q1 件，但存量只记 Q1 + Q2（第 1 期退掉的 rQ1 已离场再回流）
# 实际存量应为 (Q1 - r*Q1) + Q2 + r*Q1 = Q1 + Q2 —— 原文此处自洽。
# 但 Recycle 分支同理应为 Q1 - r*Q1 + Q2，原文写 Q1 + Q2 - r*Q1 —— 一致。OK
# 真正的问题: P1 退款 r*Q1*P1 中 P1 内生依赖双方策略，且消费者完全不预期退货。

# 数值抽查（原文图参数 A=10, c=100 ⇒ c > A，第 1 期 Q1* 是否为正？）
for (Av, cv, rv) in [(10, 100, 0.1), (10, 100, 0.3), (10, 1000, 0.1), (100, 10, 0.2)]:
    q1r = Q1_star_recycle.subs({A: Av, c: cv, r: rv, m: sp.Rational(2,5)})
    q1s = Q1_star_resell.subs({A: Av, c: cv, r: rv, n: sp.Rational(3,5)})
    p1 = pi_max1.subs({A: Av, c: cv, r: rv, m: sp.Rational(2,5)})
    p2v = pi_max2.subs({A: Av, c: cv, r: rv, n: sp.Rational(3,5)})
    print(f"A={Av}, c={cv}, r={rv}: Q1_rec={float(q1r):.3f}, Q1_res={float(q1s):.3f}, "
          f"pi_rec={float(p1):.2f}, pi_res={float(p2v):.2f}")
