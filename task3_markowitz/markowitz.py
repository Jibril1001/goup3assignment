"""
Task 3 - Markowitz mean-variance portfolio optimisation in CVXPY.

Core model (risk-aversion form):
    maximize_w   mu^T w  -  gamma * w^T Sigma w
    subject to   1^T w = 1        (exact budget: 100% invested)
                 w >= 0           (long-only: no short selling)

Frontier form (for the trade-off analysis):
    minimize_w   w^T Sigma w   s.t.  mu^T w >= r_target,  1^T w = 1,  w >= 0

Data: illustrative long-run capital-market assumptions for 8 asset classes
(annualised expected returns, volatilities, correlations). Replace DATA below
with estimates from real price history to use your own universe.

Outputs (task3_markowitz/figures, task3_markowitz/results.json):
    fig1_optimal_allocation.png   weights vs risk contribution of the optimal portfolio
    fig2_efficient_frontier.png   frontier + 20k random portfolios + max-Sharpe + CML
    fig3_allocation_path.png      how the allocation morphs along the frontier
    fig4_long_only_vs_short.png   price of the long-only constraint
    fig5_shadow_prices.png        WOW: dual variables = slope of the frontier
    fig6_robustness.png           WOW: estimation-error sensitivity and a fix
    fig7_risk_aversion.png        risk / return / Sharpe vs gamma
    inputs_correlation.png        the input correlation matrix
"""
import json
import os
import sys

import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import style
from common.style import BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, SERIES, TEXT2

style.apply()
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# =============================================================================
# Inputs
# =============================================================================
ASSETS = ["US Equity", "Intl Equity", "EM Equity", "Gov Bonds", "Corp Bonds", "Real Estate",
          "Gold", "Commodities"]
MU = np.array([0.075, 0.070, 0.090, 0.035, 0.045, 0.065, 0.040, 0.045])     # expected annual return
VOL = np.array([0.16, 0.17, 0.23, 0.05, 0.07, 0.19, 0.15, 0.20])            # annual volatility
CORR = np.array([
    [1.00, 0.80, 0.70, -0.20, 0.25, 0.70, 0.05, 0.30],
    [0.80, 1.00, 0.80, -0.15, 0.25, 0.60, 0.15, 0.35],
    [0.70, 0.80, 1.00, -0.10, 0.30, 0.55, 0.25, 0.45],
    [-0.20, -0.15, -0.10, 1.00, 0.70, 0.05, 0.30, -0.15],
    [0.25, 0.25, 0.30, 0.70, 1.00, 0.35, 0.20, 0.10],
    [0.70, 0.60, 0.55, 0.05, 0.35, 1.00, 0.10, 0.25],
    [0.05, 0.15, 0.25, 0.30, 0.20, 0.10, 1.00, 0.35],
    [0.30, 0.35, 0.45, -0.15, 0.10, 0.25, 0.35, 1.00],
])
RF = 0.02  # risk-free rate for Sharpe ratio
SIGMA = np.outer(VOL, VOL) * CORR
n = len(MU)
assert np.linalg.eigvalsh(SIGMA).min() > 0, "covariance must be positive definite"
COL = dict(zip(ASSETS, SERIES))
results = {"assets": ASSETS, "mu": MU.tolist(), "vol": VOL.tolist(), "rf": RF,
           "min_eig_sigma": float(np.linalg.eigvalsh(SIGMA).min())}


def stats(w):
    r, v = float(MU @ w), float(np.sqrt(w @ SIGMA @ w))
    return r, v, (r - RF) / v


# =============================================================================
# 1) Core model
# =============================================================================
def markowitz(gamma, long_only=True, mu=MU, max_w=None):
    w = cp.Variable(n)
    budget = cp.sum(w) == 1
    cons = [budget]
    if long_only:
        cons.append(w >= 0)
    if max_w is not None:
        cons.append(w <= max_w)
    prob = cp.Problem(cp.Maximize(mu @ w - gamma * cp.quad_form(w, SIGMA)), cons)
    prob.solve(solver="CLARABEL")
    return prob, w, cons


GAMMA = 3.0
prob, w, cons = markowitz(GAMMA)
w_opt = np.where(np.abs(w.value) < 1e-8, 0, w.value)
r_opt, v_opt, s_opt = stats(w_opt)
rc = w_opt * (SIGMA @ w_opt) / (w_opt @ SIGMA @ w_opt)  # risk contributions (sum to 1)
st = prob.solver_stats
results["optimal"] = {
    "gamma": GAMMA, "status": prob.status, "solver": st.solver_name, "iterations": st.num_iters,
    "solve_time_ms": 1000 * (st.solve_time or 0), "objective": float(prob.value),
    "weights": dict(zip(ASSETS, w_opt.round(6).tolist())),
    "sum_weights": float(w_opt.sum()), "min_weight": float(w_opt.min()),
    "expected_return": r_opt, "volatility": v_opt, "sharpe": s_opt,
    "risk_contribution": dict(zip(ASSETS, rc.round(6).tolist())),
    "budget_dual": float(cons[0].dual_value),
    "long_only_duals": dict(zip(ASSETS, np.round(cons[1].dual_value, 6).tolist())),
}

print("=" * 62)
print(" MARKOWITZ MEAN-VARIANCE  |  maximize mu'w - gamma w'Sigma w")
print("=" * 62)
print(f" Solver status   : {prob.status.upper()}")
print(f" Solver          : {st.solver_name}  ({st.num_iters} iterations, {1000*(st.solve_time or 0):.2f} ms)")
print(f" Risk aversion   : gamma = {GAMMA}")
print(f" Budget check    : sum(w) = {w_opt.sum():.10f}")
print(f" Long-only check : min(w) = {w_opt.min():.2e}")
print("-" * 62)
print(pd.DataFrame({"weight": w_opt, "risk contrib": rc, "exp. return": MU, "vol": VOL},
                   index=ASSETS).to_string(float_format=lambda x: f"{x:8.2%}"))
print("-" * 62)
print(f" Expected return {r_opt:.2%} | Volatility {v_opt:.2%} | Sharpe {s_opt:.3f}")

# ---- Fig 1: allocation vs risk contribution ----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
order = np.argsort(-w_opt)
for ax, vals, title in [(axes[0], w_opt, "Capital allocation (weights)"),
                        (axes[1], rc, "Risk contribution  wᵢ(Σw)ᵢ / σ²")]:
    ax.barh([ASSETS[i] for i in order], vals[order], color=[COL[ASSETS[i]] for i in order], height=0.6)
    for k, i in enumerate(order):
        ax.text(vals[i] + 0.005, k, f"{vals[i]:.1%}", va="center", fontsize=10.5)
    ax.set(title=title, xlim=(0, max(vals) * 1.2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
fig.suptitle(f"Optimal portfolio (γ = {GAMMA}): status '{prob.status}'  ·  return {r_opt:.2%}  ·  "
             f"volatility {v_opt:.2%}  ·  Sharpe {s_opt:.2f}", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig1_optimal_allocation.png")

# =============================================================================
# 2) Efficient frontier (min variance for target return) + dual variables
# =============================================================================
def min_var(target, long_only=True):
    w = cp.Variable(n)
    ret_c = MU @ w >= target
    budget = cp.sum(w) == 1
    cons = [ret_c, budget] + ([w >= 0] if long_only else [])
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, SIGMA)), cons)
    prob.solve(solver="CLARABEL")
    return prob, w.value, ret_c.dual_value, budget.dual_value


# global minimum-variance portfolio
wg = cp.Variable(n)
cp.Problem(cp.Minimize(cp.quad_form(wg, SIGMA)), [cp.sum(wg) == 1, wg >= 0]).solve(solver="CLARABEL")
w_gmv = wg.value
r_gmv, v_gmv, s_gmv = stats(w_gmv)

targets = np.linspace(r_gmv, MU.max(), 60)
front = []
for t in targets:
    p, wv, lam_r, nu = min_var(t)
    if p.status == "optimal":
        front.append((t, *stats(wv), float(lam_r), float(nu), wv, p.status))
F_r = np.array([f[1] for f in front]); F_v = np.array([f[2] for f in front])
F_lam = np.array([f[4] for f in front]); F_nu = np.array([f[5] for f in front])
F_W = np.array([f[6] for f in front])
results["frontier_statuses"] = sorted(set(f[7] for f in front))

# unconstrained (short selling allowed) frontier for comparison
targets_s = np.linspace(r_gmv * 0.95, MU.max() * 1.15, 60)
front_s = [stats(min_var(t, long_only=False)[1]) for t in targets_s]
S_r = np.array([f[0] for f in front_s]); S_v = np.array([f[1] for f in front_s])

# maximum-Sharpe (tangency) portfolio via the convex reformulation:
#   minimize y'Sigma y  s.t. (mu - rf)'y = 1, y >= 0;   w = y / sum(y)
y = cp.Variable(n)
cp.Problem(cp.Minimize(cp.quad_form(y, SIGMA)), [(MU - RF) @ y == 1, y >= 0]).solve(solver="CLARABEL")
w_tan = y.value / y.value.sum()
w_tan[np.abs(w_tan) < 1e-8] = 0
r_tan, v_tan, s_tan = stats(w_tan)
results["max_sharpe"] = {"weights": dict(zip(ASSETS, w_tan.round(6).tolist())),
                         "return": r_tan, "vol": v_tan, "sharpe": s_tan}
results["min_variance"] = {"weights": dict(zip(ASSETS, w_gmv.round(6).tolist())),
                           "return": r_gmv, "vol": v_gmv, "sharpe": s_gmv}

# Monte-Carlo random long-only portfolios (what you'd get by guessing)
rng = np.random.default_rng(7)
Wr = rng.dirichlet(np.full(n, 0.6), 20000)
R_r = Wr @ MU
V_r = np.sqrt(np.einsum("ij,jk,ik->i", Wr, SIGMA, Wr))
SH_r = (R_r - RF) / V_r
results["random_portfolios_best_sharpe"] = float(SH_r.max())

# ---- Fig 2: the frontier -----------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 7))
sc = ax.scatter(V_r, R_r, c=SH_r, cmap="Blues", s=4, alpha=0.6, rasterized=True)
cb = fig.colorbar(sc, ax=ax, pad=0.01)
cb.set_label("Sharpe ratio of random portfolio")
ax.plot(F_v, F_r, color=VIOLET, lw=3.5, label="efficient frontier (CVXPY, long-only)")
xs = np.linspace(0, max(VOL) * 1.05, 10)
ax.plot(xs, RF + s_tan * xs, color=RED, ls="--", lw=1.8, label=f"capital market line (Sharpe {s_tan:.2f})")
for i, a in enumerate(ASSETS):
    ax.scatter(VOL[i], MU[i], s=90, color=COL[a], edgecolor="white", lw=1.5, zorder=5)
    ax.annotate(a, (VOL[i], MU[i]), xytext=(6, 4), textcoords="offset points", fontsize=10)
ax.scatter(v_gmv, r_gmv, marker="D", s=130, color=AQUA, edgecolor="#191919", zorder=6,
           label=f"min-variance  ({r_gmv:.2%}, σ {v_gmv:.2%})")
ax.scatter(v_tan, r_tan, marker="*", s=380, color=YELLOW, edgecolor="#191919", zorder=6,
           label=f"max-Sharpe  ({r_tan:.2%}, σ {v_tan:.2%})")
ax.scatter(v_opt, r_opt, marker="o", s=160, color=RED, edgecolor="#191919", zorder=6,
           label=f"our γ={GAMMA} portfolio  ({r_opt:.2%}, σ {v_opt:.2%})")
ax.scatter([0], [RF], marker="s", s=60, color="#191919", zorder=6)
ax.annotate("risk-free", (0, RF), xytext=(6, -12), textcoords="offset points", fontsize=10)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set(xlabel="risk  (annual volatility σ)", ylabel="expected annual return",
       title="Risk–return trade-off: optimiser vs 20,000 random portfolios",
       xlim=(0, max(VOL) * 1.15), ylim=(0.015, MU.max() * 1.08))
ax.legend(loc="lower right", fontsize=9.5)
style.save(fig, f"{OUT}/fig2_efficient_frontier.png")

# ---- Fig 3: allocation path --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5.8))
ax.stackplot(F_v, F_W.T.clip(0), colors=[COL[a] for a in ASSETS], labels=ASSETS,
             edgecolor="white", linewidth=0.6)
for v, lab, yy in [(v_gmv, "min-variance", 0.04), (v_tan, "max-Sharpe", 0.11), (v_opt, f"γ={GAMMA}", 0.18)]:
    ax.axvline(v, color="#191919", ls="--", lw=1.2)
    ax.text(v + 0.001, yy, lab, ha="left", fontsize=10, transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
ax.xaxis.set_major_locator(plt.MultipleLocator(0.02))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set(xlim=(F_v.min(), F_v.max()), ylim=(0, 1), xlabel="portfolio volatility along the frontier",
       ylabel="allocation")
ax.set_title("How the optimal allocation changes as we accept more risk", pad=12)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
ax.grid(False)
style.save(fig, f"{OUT}/fig3_allocation_path.png")

# ---- Fig 4: long-only vs short-selling ---------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(S_v, S_r, color=ORANGE, lw=3, ls="--", label="budget only (short selling allowed)")
ax.plot(F_v, F_r, color=VIOLET, lw=3.5, label="budget + long-only")
ax.fill_betweenx(F_r, F_v, np.interp(F_r, S_r, S_v), color=ORANGE, alpha=0.12, lw=0)
for i, a in enumerate(ASSETS):
    ax.scatter(VOL[i], MU[i], s=70, color=COL[a], edgecolor="white", zorder=5)
    ax.annotate(a, (VOL[i], MU[i]), xytext=(5, 3), textcoords="offset points", fontsize=9)
ax.text(0.03, 0.70, "shaded area = extra risk forced\nby the long-only constraint\n"
        "(shorting extends the frontier\nbeyond the best single asset)", transform=ax.transAxes,
        ha="left", va="top", fontsize=10, color=TEXT2)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set(xlabel="volatility σ", ylabel="expected return", title="The price of the long-only constraint",
       xlim=(0, max(VOL) * 1.08))
ax.legend(loc="upper left")
style.save(fig, f"{OUT}/fig4_long_only_vs_short.png")

# ---- Fig 5: shadow prices (duality!) -----------------------------------------
# Sensitivity theorem: d p*(r) / d r = lambda*(r) where p*(r) = min variance at target r.
F_var = F_v**2
num_slope = np.gradient(F_var, F_r)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))
ax = axes[0]
ax.plot(F_r, F_var, color=VIOLET, lw=3, label="min variance p*(r)")
for k in [12, 30, 48]:
    rr = np.linspace(F_r[k] - 0.006, F_r[k] + 0.006, 5)
    ax.plot(rr, F_var[k] + F_lam[k] * (rr - F_r[k]), color=RED, lw=2)
    ax.scatter(F_r[k], F_var[k], color=RED, zorder=5)
ax.plot([], [], color=RED, lw=2, label="tangent with slope = dual variable λ*")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set(xlabel="target return r", ylabel="portfolio variance", title="Dual variable = slope of the frontier")
ax.legend(loc="upper left")
ax = axes[1]
cut = slice(0, -3)  # last points: only EM Equity left, the slope blows up (corner of the feasible set)
ax.plot(F_r[cut], F_lam[cut], color=BLUE, lw=3, label="λ*  from CVXPY (return constraint dual)")
ax.plot(F_r[1:-3], num_slope[1:-3], "o", color=ORANGE, ms=5, label="numerical slope  dp*/dr (finite differences)")
ax.plot(F_r[cut], np.abs(F_nu[cut]), color=AQUA, lw=2, ls="--", label="|ν*|  budget-constraint shadow price")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set(xlabel="target return r", ylabel="marginal variance cost",
       title="Shadow price: the cost of 1 more unit of return")
ax.legend(loc="upper left", fontsize=10)
fig.suptitle("Duality in finance: Lagrange multipliers price the constraints", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig5_shadow_prices.png")
mask = slice(2, -3)
results["shadow_price_check_max_rel_err"] = float(
    np.max(np.abs(F_lam[mask] - num_slope[mask]) / np.maximum(np.abs(F_lam[mask]), 1e-9)))

# ---- Fig 6: robustness to estimation error -----------------------------------
# Expected returns are notoriously hard to estimate. Perturb mu by realistic noise
# (std 1.5% p.a.) and watch the "optimal" weights jump; then add a 35% cap per asset.
B = 300
noise = rng.normal(0, 0.015, (B, n))
W_plain, W_cap = [], []
for k in range(B):
    W_plain.append(markowitz(GAMMA, mu=MU + noise[k])[1].value)
    W_cap.append(markowitz(GAMMA, mu=MU + noise[k], max_w=0.35)[1].value)
W_plain, W_cap = np.array(W_plain), np.array(W_cap)
results["robustness"] = {
    "noise_std": 0.015, "trials": B,
    "avg_weight_std_plain": float(W_plain.std(0).mean()),
    "avg_weight_std_capped": float(W_cap.std(0).mean()),
}
fig, ax = plt.subplots(figsize=(13, 5.5))
pos = np.arange(n)
bp1 = ax.boxplot(W_plain, positions=pos - 0.18, widths=0.32, patch_artist=True, showfliers=False)
bp2 = ax.boxplot(W_cap, positions=pos + 0.18, widths=0.32, patch_artist=True, showfliers=False)
for bp, c in [(bp1, ORANGE), (bp2, BLUE)]:
    for b in bp["boxes"]:
        b.set(facecolor=c, alpha=0.55, edgecolor=c)
    for part in ("whiskers", "caps", "medians"):
        for l in bp[part]:
            l.set(color=c, lw=1.5)
ax.scatter(pos, w_opt, marker="_", s=400, color="#191919", lw=2.5, zorder=5, label="weight with true μ")
ax.plot([], [], color=ORANGE, lw=8, alpha=0.55, label=f"plain Markowitz (avg std {W_plain.std(0).mean():.1%})")
ax.plot([], [], color=BLUE, lw=8, alpha=0.55, label=f"+ 35% position cap (avg std {W_cap.std(0).mean():.1%})")
ax.set_xticks(pos, ASSETS)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set(ylabel="optimal weight", title=f"Estimation error: {B} re-solves with μ ± 1.5% noise")
ax.legend(loc="upper right", fontsize=10)
ax.grid(axis="x", visible=False)
style.save(fig, f"{OUT}/fig6_robustness.png")

# ---- Fig 7: risk aversion sweep ----------------------------------------------
gammas = np.logspace(-1, 2, 40)
G = []
for g in gammas:
    p, wv, c = markowitz(g)
    G.append((*stats(wv.value), int((wv.value > 1e-4).sum()), p.status))
G_r, G_v, G_s, G_k = (np.array([x[i] for x in G]) for i in range(4))
results["gamma_sweep_statuses"] = sorted(set(x[4] for x in G))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
axes[0].semilogx(gammas, G_r, color=BLUE, lw=2.5, label="expected return")
axes[0].semilogx(gammas, G_v, color=ORANGE, lw=2.5, label="volatility")
axes[0].yaxis.set_major_locator(plt.MultipleLocator(0.04))
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[2].yaxis.set_major_locator(plt.MultipleLocator(1))
axes[0].set(xlabel="risk aversion γ (log)", title="Return & risk fall as γ rises")
axes[0].legend()
axes[1].semilogx(gammas, G_s, color=VIOLET, lw=2.5)
axes[1].axhline(s_tan, color=RED, ls="--", lw=1.2)
axes[1].text(gammas[0], s_tan * 1.01, " max-Sharpe", color=RED, fontsize=10, va="bottom")
axes[1].set(xlabel="risk aversion γ (log)", ylabel="Sharpe ratio", title="Sharpe peaks at a sweet spot")
axes[2].semilogx(gammas, G_k, color=GREEN, lw=2.5, drawstyle="steps-mid")
axes[2].set(xlabel="risk aversion γ (log)", ylabel="# assets held (w > 0.01%)",
            title="More risk-averse → more diversified")
for a in axes:
    a.axvline(GAMMA, color="#999999", ls=":", lw=1.2)
fig.tight_layout()
style.save(fig, f"{OUT}/fig7_risk_aversion.png")

# ---- inputs heatmap ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(CORR, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(n), ASSETS, rotation=40, ha="right")
ax.set_yticks(range(n), ASSETS)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{CORR[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(CORR[i, j]) > 0.6 else "#191919")
ax.grid(False)
fig.colorbar(im, ax=ax, label="correlation")
ax.set_title("Input: asset correlation matrix (Σ = D·R·D)")
style.save(fig, f"{OUT}/inputs_correlation.png")

with open(os.path.join(HERE, "results.json"), "w") as fh:
    json.dump(results, fh, indent=2, default=float)

print(f"\nMax-Sharpe portfolio : return {r_tan:.2%}, vol {v_tan:.2%}, Sharpe {s_tan:.3f}")
print(f"Best random portfolio: Sharpe {SH_r.max():.3f}  (of 20,000)")
print(f"Min-variance         : return {r_gmv:.2%}, vol {v_gmv:.2%}")
print(f"Frontier statuses    : {results['frontier_statuses']}  ({len(front)} points)")
print(f"Shadow price vs numerical slope, max rel. error: {results['shadow_price_check_max_rel_err']:.2e}")
print(f"Robustness avg weight std: plain {W_plain.std(0).mean():.2%} -> capped {W_cap.std(0).mean():.2%}")
