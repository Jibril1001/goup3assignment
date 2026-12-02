"""
Task 1 - Principle of Duality: figures for the presentation.

Generates:
  fig1_primal_dual_lagrangian.png  Boyd's classic example: Lagrangians L(x, lam) are lower bounds
  fig2_dual_function.png           g(lam) <= p*  (weak duality) and max g = p* (strong duality)
  fig3_geometry_gap.png            The (constraint, objective) picture: convex -> no gap, nonconvex -> gap
  fig4_certificate.png             WOW: primal & dual objectives squeeze the optimum while training an SVM
  anim_dual_envelope.gif           WOW: animation - the dual function is the lower envelope of Lagrangians

Run:  python task1_duality/duality_visuals.py
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import style
from common.style import BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN, TEXT2

style.apply()
OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Example 1 (convex, Boyd & Vandenberghe 5.1.5):
#   minimize  f0(x) = x^2 + 1
#   s.t.      f1(x) = (x-2)(x-4) <= 0        ->  feasible set [2, 4],  x* = 2,  p* = 5
# Lagrangian  L(x, lam) = x^2 + 1 + lam (x-2)(x-4)
# Dual        g(lam) = -9 lam^2/(1+lam) + 1 + 8 lam   (lam >= 0),  lam* = 2,  d* = 5
# ---------------------------------------------------------------------------
f0 = lambda x: x**2 + 1
f1 = lambda x: (x - 2) * (x - 4)
L = lambda x, lam: f0(x) + lam * f1(x)


def g(lam):
    lam = np.asarray(lam, dtype=float)
    return -9 * lam**2 / (1 + lam) + 1 + 8 * lam


P_STAR, X_STAR, LAM_STAR = 5.0, 2.0, 2.0
x = np.linspace(-1, 5, 600)

# ---- Figure 1: primal problem + Lagrangians --------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
ax.axvspan(2, 4, color=AQUA, alpha=0.12, lw=0)
ax.text(3, 26, "feasible set\n2 ≤ x ≤ 4", ha="center", color=TEXT2, fontsize=11)
ax.plot(x, f0(x), color=BLUE, lw=3, label=r"objective $f_0(x)=x^2+1$")
ax.plot(x, f1(x), color=ORANGE, lw=2, ls="--", label=r"constraint $f_1(x)=(x-2)(x-4)$")
for lam, a in zip([0.5, 1.0, 2.0, 3.0], [0.35, 0.55, 1.0, 0.55]):
    ax.plot(x, L(x, lam), color=VIOLET, lw=1.5 if lam != 2 else 2.5, alpha=a)
    xm = 3 * lam / (1 + lam)
    ax.plot(xm, L(xm, lam), "o", color=VIOLET, ms=6, alpha=a)
ax.plot([], [], color=VIOLET, label=r"Lagrangian $L(x,\lambda)$, $\lambda=0.5,1,2,3$")
ax.plot(X_STAR, P_STAR, "*", color=RED, ms=20, zorder=5, label=r"optimum $x^*=2,\ p^*=5$")
ax.axhline(P_STAR, color=RED, lw=1, ls=":")
ax.set(xlim=(-1, 5), ylim=(-5, 30), xlabel="x", ylabel="value",
       title="Primal problem and its Lagrangians")
ax.legend(loc="upper left", fontsize=10)
ax.text(2.15, -3.6, "each dot = min of L(x, λ) ≤ p*", fontsize=10.5, color=TEXT2)
style.save(fig, f"{OUT}/fig1_primal_dual_lagrangian.png")

# ---- Figure 2: dual function -----------------------------------------------
lam = np.linspace(0, 8, 400)
fig, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(lam, g(lam), P_STAR, color=BLUE, alpha=0.08, lw=0)
ax.plot(lam, g(lam), color=BLUE, lw=3, label=r"dual function $g(\lambda)=\min_x L(x,\lambda)$")
ax.axhline(P_STAR, color=RED, lw=2, ls="--", label=r"primal optimum $p^*=5$")
ax.plot(LAM_STAR, g(LAM_STAR), "*", color=RED, ms=20, zorder=5,
        label=r"$d^*=\max_\lambda g(\lambda)=5$  at $\lambda^*=2$")
ax.text(5.2, 3.2, "WEAK duality:\ng(λ) ≤ p*  for every λ ≥ 0", fontsize=11, color=TEXT2)
ax.annotate("STRONG duality:\nd* = p*  (gap = 0)", xy=(2, 5), xytext=(2.8, 6.3), fontsize=11,
            color=TEXT2, arrowprops=dict(arrowstyle="->", color=TEXT2))
ax.set(xlim=(0, 8), ylim=(0, 7), xlabel=r"Lagrange multiplier $\lambda$", ylabel=r"$g(\lambda)$",
       title="The dual problem: maximise the best lower bound")
ax.legend(loc="lower right", fontsize=10)
style.save(fig, f"{OUT}/fig2_dual_function.png")

# ---- Figure 3: geometry of the duality gap ---------------------------------
# Set G = {(f1(x), f0(x))}. The dual finds the highest supporting line with slope -lam;
# its intercept at u = 0 is g(lam). p* is the lowest point of G with u <= 0.
xs = np.linspace(-2.0, 2.0, 2000)
cases = {
    "Convex problem  →  strong duality": (lambda x: (x - 1) ** 2, lambda x: x),
    "Non-convex problem  →  duality gap": (lambda x: (x**2 - 1) ** 2 - 0.8 * x, lambda x: x),
}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (title, (F0, F1)) in zip(axes, cases.items()):
    u, t = F1(xs), F0(xs)
    feas = u <= 0
    p_star = t[feas].min()
    lams = np.linspace(0, 6, 3001)
    gvals = np.array([np.min(t + l * u) for l in lams])
    i = gvals.argmax()
    d_star, l_star = gvals[i], lams[i]
    ax.axvspan(u.min(), 0, color=AQUA, alpha=0.10, lw=0)
    ax.plot(u, t, color=BLUE, lw=3, label=r"$\mathcal{G}=\{(f_1(x),\,f_0(x))\}$")
    uu = np.linspace(u.min(), u.max(), 10)
    ax.plot(uu, d_star - l_star * uu, color=VIOLET, lw=2,
            label=fr"best supporting line (slope $-\lambda^*={-l_star:.2f}$)")
    ax.plot(0, p_star, "*", color=RED, ms=18, zorder=5, label=fr"$p^*={p_star:.2f}$")
    ax.plot(0, d_star, "o", color=VIOLET, ms=10, zorder=5, label=fr"$d^*={d_star:.2f}$")
    gap = p_star - d_star
    if gap > 0.05:
        ax.annotate("", xy=(0.05, d_star), xytext=(0.05, p_star),
                    arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
        ax.text(0.12, (p_star + d_star) / 2, f"duality gap\n= {gap:.2f}", color=RED, fontsize=11,
                va="center")
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set(title=title, xlabel=r"constraint value $u=f_1(x)$", ylabel=r"objective $t=f_0(x)$",
           ylim=(-1.5, 6))
    ax.legend(loc="upper right", fontsize=9.5)
    ax.text(u.min() + 0.05, -1.3, "feasible (u ≤ 0)", color=TEXT2, fontsize=10)
fig.suptitle("Geometry of duality: the dual can only 'see' the convex hull", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig3_geometry_gap.png")

# ---- Figure 4 (WOW): duality gap as a live certificate of optimality ---------
# Linear soft-margin SVM trained by dual coordinate ascent (Hsieh et al. 2008, the
# algorithm inside LIBLINEAR). After every epoch we evaluate BOTH objectives:
#   primal P(w)     = 1/2||w||^2 + C sum max(0, 1 - y_i w.x_i)
#   dual   D(alpha) = sum alpha_i - 1/2 ||sum alpha_i y_i x_i||^2
# Weak duality guarantees D <= p* <= P, so P - D bounds how far from optimal we are.
rng = np.random.default_rng(0)
n, d, C = 400, 2, 1.0
Xa = np.vstack([rng.normal([1.5, 1.5], 1.0, (n // 2, d)), rng.normal([-1.5, -1.5], 1.0, (n // 2, d))])
Xa = np.hstack([Xa, np.ones((n, 1))])  # absorb bias
ya = np.r_[np.ones(n // 2), -np.ones(n // 2)]
alpha = np.zeros(n)
w = np.zeros(d + 1)
Qii = (Xa**2).sum(1)
P_hist, D_hist = [], []
for epoch in range(90):
    for i in rng.permutation(n):
        G = ya[i] * w @ Xa[i] - 1
        a_old = alpha[i]
        alpha[i] = min(max(a_old - G / Qii[i], 0), C)
        w += (alpha[i] - a_old) * ya[i] * Xa[i]
    P_hist.append(0.5 * w @ w + C * np.maximum(0, 1 - ya * (Xa @ w)).sum())
    D_hist.append(alpha.sum() - 0.5 * w @ w)
P_hist, D_hist = np.array(P_hist), np.array(D_hist)
ep = np.arange(1, len(P_hist) + 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
ax.plot(ep, P_hist, color=BLUE, lw=2.5, label="primal objective P(w)  (upper bound)")
ax.plot(ep, D_hist, color=ORANGE, lw=2.5, label="dual objective D(α)  (lower bound)")
ax.fill_between(ep, D_hist, P_hist, color=VIOLET, alpha=0.10, lw=0)
ax.set(xlabel="epoch (first 30)", ylabel="objective value", title="Primal and dual squeeze the optimum")
ax.set_xlim(0, 30)
ax.set_ylim(D_hist[0] - 1, P_hist.max() + 1)
ax.legend(loc="center right", fontsize=10)
ax = axes[1]
gap = np.maximum(P_hist - D_hist, 1e-16)
ax.semilogy(ep, gap, color=VIOLET, lw=2.5)
ax.axhline(1e-3, color=RED, ls="--", lw=1.5)
ax.text(ep[-1], 1.4e-3, "stop: gap < 10⁻³", ha="right", color=RED, fontsize=10)
ax.set(xlabel="epoch", ylabel="duality gap  P − D  (log)",
       title="Duality gap = provable distance to optimum")
fig.suptitle("Duality in ML practice: a free stopping certificate while training an SVM",
             fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig4_certificate.png")

# ---- Animation (WOW): dual function as lower envelope -----------------------
lam_grid = np.linspace(0, 6, 90)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
a1.axvspan(2, 4, color=AQUA, alpha=0.12, lw=0)
a1.plot(x, f0(x), color=BLUE, lw=3, label=r"$f_0(x)$")
a1.axhline(P_STAR, color=RED, ls=":", lw=1)
(lline,) = a1.plot([], [], color=VIOLET, lw=2.5, label=r"$L(x,\lambda)$")
(lmin,) = a1.plot([], [], "o", color=VIOLET, ms=9)
a1.set(xlim=(-1, 5), ylim=(-5, 30), xlabel="x", title="Lagrangian for current λ")
a1.legend(loc="upper left")
lam_txt = a1.text(3.2, 24, "", fontsize=13, color=TEXT2)
a2.plot(lam_grid, g(lam_grid), color=BLUE, lw=1, alpha=0.25)
a2.axhline(P_STAR, color=RED, ls="--", lw=2, label=r"$p^*=5$")
(gtrace,) = a2.plot([], [], color=BLUE, lw=3, label=r"$g(\lambda)$ traced")
(gdot,) = a2.plot([], [], "o", color=VIOLET, ms=10)
a2.set(xlim=(0, 6), ylim=(0, 7), xlabel=r"$\lambda$", title=r"Dual function $g(\lambda)$ ≤ $p^*$")
a2.legend(loc="lower right")
fig.tight_layout()


def frame(k):
    lmb = lam_grid[k]
    lline.set_data(x, L(x, lmb))
    xm = 3 * lmb / (1 + lmb)
    lmin.set_data([xm], [L(xm, lmb)])
    gtrace.set_data(lam_grid[: k + 1], g(lam_grid[: k + 1]))
    gdot.set_data([lmb], [g(lmb)])
    lam_txt.set_text(f"λ = {lmb:.2f}\ng(λ) = {g(lmb):.2f}")
    return lline, lmin, gtrace, gdot, lam_txt


anim = FuncAnimation(fig, frame, frames=len(lam_grid), blit=True)
anim.save(f"{OUT}/anim_dual_envelope.gif", writer=PillowWriter(fps=15), dpi=90)
plt.close(fig)
print("saved", f"{OUT}/anim_dual_envelope.gif")

print(f"\nCertificate run: final primal={P_hist[-1]:.6f} dual={D_hist[-1]:.6f} gap={gap[-1]:.2e}")
