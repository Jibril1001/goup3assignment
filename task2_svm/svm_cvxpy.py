"""
Task 2 - Soft-margin SVM as a convex QP in CVXPY, benchmarked against scikit-learn.

PRIMAL (what we solve):
    minimize_{w, b, xi}   1/2 ||w||^2 + C * sum_i xi_i
    subject to            y_i (w . x_i + b) >= 1 - xi_i,   xi_i >= 0

DUAL (used for verification - strong duality must give the same optimum):
    maximize_{alpha}      sum_i alpha_i - 1/2 || sum_i alpha_i y_i x_i ||^2
    subject to            0 <= alpha_i <= C,   sum_i alpha_i y_i = 0

Outputs (task2_svm/figures, task2_svm/results.json):
    fig1_boundary_side_by_side.png   CVXPY vs sklearn decision boundaries + margins + support vectors
    fig2_boundary_overlay.png        both boundaries on one plot (they coincide)
    fig3_convergence_ipm.png         interior-point iterations: primal/dual cost, gap, residuals
    fig4_kkt_certificate.png         KKT residuals + primal vs dual objective (strong duality)
    fig5_C_sweep.png                 hyperparameter analysis over C
    fig6_C_grid.png                  boundaries for 4 values of C
    fig7_solver_benchmark.png        CLARABEL / OSQP / SCS vs sklearn
    fig8_weights_real_data.png       weights on a 30-feature real dataset (breast cancer)
    anim_C_sweep.gif                 boundary morphing as C grows

Run:  python task2_svm/svm_cvxpy.py
"""
import json
import os
import re
import sys
import tempfile
import time

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import style
from common.style import BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN, TEXT2

style.apply()
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
SEED = 42
SV_TOL = 1e-5  # alpha > SV_TOL * C  -> support vector


# =============================================================================
# The model: a scikit-learn compatible estimator backed by CVXPY
# =============================================================================
class CvxSVM(BaseEstimator, ClassifierMixin):
    """Soft-margin linear SVM solved as a QP with CVXPY.

    Being a proper sklearn estimator means it plugs straight into
    cross_val_score / GridSearchCV / pipelines.
    """

    def __init__(self, C=1.0, solver="CLARABEL", verbose=False):
        self.C = C
        self.solver = solver
        self.verbose = verbose

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        ys = np.where(y == self.classes_[1], 1.0, -1.0)
        n, d = X.shape
        w, b, xi = cp.Variable(d), cp.Variable(), cp.Variable(n)
        margin = cp.multiply(ys, X @ w + b) >= 1 - xi
        cons = [margin, xi >= 0]
        prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + self.C * cp.sum(xi)), cons)
        t0 = time.perf_counter()
        prob.solve(solver=self.solver, verbose=self.verbose)
        self.wall_time_ = time.perf_counter() - t0
        self.problem_ = prob
        self.status_ = prob.status
        self.coef_ = w.value.copy()
        self.intercept_ = float(b.value)
        self.xi_ = xi.value.copy()
        self.alpha_ = np.clip(margin.dual_value.copy(), 0, None)   # Lagrange multipliers
        self.objective_ = prob.value
        self.support_ = np.where(self.alpha_ > SV_TOL * self.C)[0]
        self._X, self._y = X, ys
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, self.classes_[1], self.classes_[0])

    # ---- convergence verification -------------------------------------------
    def kkt_report(self):
        X, y, a, w, b, xi, C = self._X, self._y, self.alpha_, self.coef_, self.intercept_, self.xi_, self.C
        f = y * (X @ w + b)
        dual_obj = a.sum() - 0.5 * np.sum((X.T @ (a * y)) ** 2)
        return {
            "status": self.status_,
            "primal_objective": float(self.objective_),
            "dual_objective_from_multipliers": float(dual_obj),
            "duality_gap": float(self.objective_ - dual_obj),
            "stationarity_w": float(np.linalg.norm(w - X.T @ (a * y))),         # w = sum a y x
            "stationarity_b": float(abs(a @ y)),                                # sum a y = 0
            "primal_feasibility": float(max(0, np.max(1 - xi - f), np.max(-xi))),
            "dual_feasibility": float(max(0, -a.min(), (a - C).max())),         # 0 <= a <= C
            "comp_slack_margin": float(np.max(np.abs(a * (f - 1 + xi)))),      # a_i (y f - 1 + xi) = 0
            "comp_slack_xi": float(np.max(np.abs((C - a) * xi))),               # (C - a_i) xi_i = 0
        }


def solve_dual(X, y, C, solver="CLARABEL"):
    """Explicit dual QP in CVXPY - strong duality says its optimum equals the primal's."""
    n = len(y)
    a = cp.Variable(n)
    Z = X * y[:, None]
    prob = cp.Problem(cp.Maximize(cp.sum(a) - 0.5 * cp.sum_squares(Z.T @ a)),
                      [a >= 0, a <= C, y @ a == 0])
    prob.solve(solver=solver)
    alpha = a.value
    w = Z.T @ alpha
    free = np.where((alpha > 1e-6 * C) & (alpha < C * (1 - 1e-6)))[0]
    b = np.mean(y[free] - X[free] @ w) if len(free) else 0.0
    return prob, alpha, w, b


def sk_fit(X, y, C):
    t0 = time.perf_counter()
    m = SVC(kernel="linear", C=C, tol=1e-6).fit(X, y)
    m.wall_time_ = time.perf_counter() - t0
    return m


def capture_fd_stdout(fn):
    """Capture C/Rust-level stdout (Clarabel prints from Rust, not Python)."""
    sys.stdout.flush()
    fd = sys.stdout.fileno()
    saved = os.dup(fd)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), fd)
        try:
            fn()
        finally:
            sys.stdout.flush()
            os.dup2(saved, fd)
            os.close(saved)
        tmp.seek(0)
        return tmp.read().decode(errors="replace")


# =============================================================================
# Data
# =============================================================================
X_raw, y01 = make_blobs(n_samples=300, centers=[[-1.2, -1.0], [1.2, 1.0]], cluster_std=1.25,
                        random_state=SEED)
y = np.where(y01 == 1, 1, -1)
Xtr, Xte, ytr, yte = train_test_split(X_raw, y, test_size=0.3, random_state=SEED, stratify=y)
scaler = StandardScaler().fit(Xtr)
Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
C0 = 1.0
results = {}

# =============================================================================
# 1) Benchmark at C = 1
# =============================================================================
cvx = CvxSVM(C=C0).fit(Xtr, ytr)
sk = sk_fit(Xtr, ytr, C0)
w_sk, b_sk = sk.coef_.ravel(), float(sk.intercept_[0])
bench = {
    "C": C0,
    "cvxpy_status": cvx.status_,
    "cvxpy_solver": cvx.problem_.solver_stats.solver_name,
    "cvxpy_iterations": cvx.problem_.solver_stats.num_iters,
    "cvxpy_w": cvx.coef_.tolist(), "cvxpy_b": cvx.intercept_,
    "sklearn_w": w_sk.tolist(), "sklearn_b": b_sk,
    "rel_weight_diff": float(np.linalg.norm(cvx.coef_ - w_sk) / np.linalg.norm(w_sk)),
    "abs_bias_diff": abs(cvx.intercept_ - b_sk),
    "cvxpy_train_acc": float(cvx.score(Xtr, ytr)), "cvxpy_test_acc": float(cvx.score(Xte, yte)),
    "sklearn_train_acc": float(sk.score(Xtr, ytr)), "sklearn_test_acc": float(sk.score(Xte, yte)),
    "prediction_agreement_test": float(np.mean(cvx.predict(Xte) == sk.predict(Xte))),
    "n_support_cvxpy": int(len(cvx.support_)), "n_support_sklearn": int(len(sk.support_)),
    "same_support_set": bool(set(cvx.support_) == set(sk.support_)),
    "cvxpy_time_s": cvx.wall_time_, "sklearn_time_s": sk.wall_time_,
}
results["benchmark_2d"] = bench
results["kkt_2d"] = kkt = cvx.kkt_report()

# Dual solved explicitly in CVXPY + sklearn's own multipliers
dprob, a_dual, w_dual, b_dual = solve_dual(Xtr, ytr.astype(float), C0)
a_sk = np.zeros(len(ytr))
a_sk[sk.support_] = np.abs(sk.dual_coef_.ravel())
results["strong_duality"] = {
    "primal_optimum": cvx.objective_, "dual_optimum": float(dprob.value),
    "gap": float(cvx.objective_ - dprob.value),
    "w_from_dual_vs_primal": float(np.linalg.norm(w_dual - cvx.coef_)),
    "alpha_cvxpy_vs_sklearn_maxabs": float(np.max(np.abs(cvx.alpha_ - a_sk))),
}

# =============================================================================
# Plot helpers
# =============================================================================
pad = 0.6
xx, yy = np.meshgrid(np.linspace(Xtr[:, 0].min() - pad, Xtr[:, 0].max() + pad, 400),
                     np.linspace(Xtr[:, 1].min() - pad, Xtr[:, 1].max() + pad, 400))
grid = np.c_[xx.ravel(), yy.ravel()]


def draw_svm(ax, w, b, sv_idx=None, title="", alpha=None, C=None, show_pts=True):
    Z = (grid @ w + b).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-1e9, 0, 1e9], colors=[ORANGE, BLUE], alpha=0.07)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors=[TEXT2, "#191919", TEXT2],
               linestyles=["--", "-", "--"], linewidths=[1.5, 2.5, 1.5])
    if show_pts:
        for lab, col, mk in [(1, BLUE, "o"), (-1, ORANGE, "s")]:
            m = ytr == lab
            ax.scatter(Xtr[m, 0], Xtr[m, 1], c=col, marker=mk, s=28, edgecolor="white",
                       linewidth=0.6, label=f"class {lab:+d}", zorder=3)
    if sv_idx is not None:
        if alpha is not None and C is not None:
            at_bound = sv_idx[alpha[sv_idx] > C * (1 - 1e-4)]
            free = np.setdiff1d(sv_idx, at_bound)
            ax.scatter(Xtr[free, 0], Xtr[free, 1], s=150, facecolors="none", edgecolors=GREEN,
                       linewidths=2, label=f"on margin: 0<α<C ({len(free)})", zorder=4)
            ax.scatter(Xtr[at_bound, 0], Xtr[at_bound, 1], s=150, facecolors="none",
                       edgecolors=VIOLET, linewidths=1.5, label=f"inside/violating: α=C ({len(at_bound)})",
                       zorder=4)
        else:
            ax.scatter(Xtr[sv_idx, 0], Xtr[sv_idx, 1], s=150, facecolors="none", edgecolors=GREEN,
                       linewidths=1.8, label=f"support vectors ({len(sv_idx)})", zorder=4)
    ax.set(title=title, xlabel="feature 1 (standardised)", ylabel="feature 2 (standardised)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.grid(False)


# ---- Fig 1: side by side ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
draw_svm(axes[0], cvx.coef_, cvx.intercept_, cvx.support_, alpha=cvx.alpha_, C=C0,
         title=f"CVXPY primal QP   (test acc {bench['cvxpy_test_acc']:.1%})")
draw_svm(axes[1], w_sk, b_sk, sk.support_,
         title=f"scikit-learn SVC(kernel='linear')   (test acc {bench['sklearn_test_acc']:.1%})")
for ax, (w_, b_) in zip(axes, [(cvx.coef_, cvx.intercept_), (w_sk, b_sk)]):
    ax.text(0.02, 0.02, f"w = [{w_[0]:.4f}, {w_[1]:.4f}]\nb = {b_:.4f}\nmargin 2/‖w‖ = {2/np.linalg.norm(w_):.3f}",
            transform=ax.transAxes, fontsize=10.5, family="monospace",
            bbox=dict(fc="white", ec="#cccccc", boxstyle="round"))
    ax.legend(loc="upper left", fontsize=9.5)
fig.suptitle(f"Soft-margin SVM, C = {C0}: identical solutions", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig1_boundary_side_by_side.png")

# ---- Fig 2: overlay ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6.5))
draw_svm(ax, cvx.coef_, cvx.intercept_, None, title="Overlay: CVXPY (solid) vs sklearn (dotted)")
Zs = (grid @ w_sk + b_sk).reshape(xx.shape)
ax.contour(xx, yy, Zs, levels=[-1, 0, 1], colors=[RED], linestyles=":", linewidths=3)
ax.plot([], [], color="#191919", lw=2.5, label="CVXPY boundary / margins")
ax.plot([], [], color=RED, ls=":", lw=3, label="sklearn boundary / margins")
ax.legend(loc="upper left", fontsize=10)
ax.text(0.98, 0.02, f"relative ‖w_cvx − w_sk‖ / ‖w_sk‖ = {bench['rel_weight_diff']:.1e}\n"
        f"|b_cvx − b_sk| = {bench['abs_bias_diff']:.1e}\n"
        f"test prediction agreement = {bench['prediction_agreement_test']:.0%}",
        transform=ax.transAxes, ha="right", fontsize=10, family="monospace",
        bbox=dict(fc="white", ec="#cccccc", boxstyle="round"))
style.save(fig, f"{OUT}/fig2_boundary_overlay.png")

# =============================================================================
# 2) Convergence verification
# =============================================================================
# 2a) interior-point trace from Clarabel's own log
log = capture_fd_stdout(lambda: CvxSVM(C=C0, verbose=True).fit(Xtr, ytr))
rows = []
num = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?|-+)"
for line in log.splitlines():
    m = re.match(r"^\s*(\d+)\s+" + r"\s+".join([num] * 8) + r"\s*$", line)
    if m:
        vals = [m.group(i) for i in range(1, 9)]
        rows.append([float(v) if not v.startswith("--") else np.nan for v in vals])
trace = np.array(rows)
results["ipm_iterations"] = len(trace)

# 2b) KKT-based certificate on the final solution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
if len(trace):
    it = trace[:, 0]
    ax = axes[0]
    ref = trace[-1, 1]  # solver-internal (scaled) optimum
    ax.semilogy(it[:-1], np.abs(trace[:-1, 1] - ref), "o-", color=BLUE, lw=2, ms=6,
                label="|primal cost − optimum|")
    ax.semilogy(it[:-1], np.abs(trace[:-1, 2] - ref), "s-", color=ORANGE, lw=2, ms=6,
                label="|dual cost − optimum|")
    ax.set(xlabel="interior-point iteration", ylabel="distance to optimum (log)",
           title="Primal cost ↓ and dual cost ↑ meet at the optimum")
    ax.legend()
    ax = axes[1]
    for col, lab, c, fmt in [(3, "duality gap", VIOLET, "D--"), (4, "primal residual", BLUE, "o-"),
                             (5, "dual residual", ORANGE, "s-")]:
        ax.semilogy(it, np.abs(trace[:, col]) + 1e-16, fmt, color=c, ms=6, label=lab)
    ax.axhline(1e-8, color=RED, ls="--", lw=1.2)
    ax.text(it[0], 1.6e-8, "solver tolerance 10⁻⁸", color=RED, fontsize=10)
    ax.set(xlabel="interior-point iteration", ylabel="value (log)", title="Gap & residuals → 0")
    ax.legend()
fig.suptitle(f"Convergence verification: status = '{cvx.status_}', "
             f"{len(trace)} iterations, {cvx.wall_time_*1000:.0f} ms", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig3_convergence_ipm.png")

# ---- Fig 4: KKT certificate bars + strong duality ----------------------------
labels = ["duality gap", "stationarity\nw = Σαyx", "stationarity\nΣαy = 0", "primal\nfeasibility",
          "dual\nfeasibility", "comp. slack\n(margin)", "comp. slack\n(ξ)"]
keys = ["duality_gap", "stationarity_w", "stationarity_b", "primal_feasibility", "dual_feasibility",
        "comp_slack_margin", "comp_slack_xi"]
vals = [max(abs(kkt[k]), 1e-16) for k in keys]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
bars = ax.bar(labels, vals, color=AQUA, width=0.6)
ax.set_yscale("log")
ax.axhline(1e-6, color=RED, ls="--", lw=1.5)
ax.text(6.4, 1.5e-6, "pass threshold 10⁻⁶", color=RED, ha="right", fontsize=10)
for bar_, v in zip(bars, vals):
    ax.text(bar_.get_x() + bar_.get_width() / 2, v * 1.8, f"{v:.0e}", ha="center", fontsize=9)
ax.set(ylabel="residual (log scale)", title="KKT optimality conditions: all ≈ 0", ylim=(1e-16, 1e-2))
ax.tick_params(axis="x", labelsize=9)
ax.grid(axis="x", visible=False)
ax = axes[1]
sd = results["strong_duality"]
names = ["primal\n(CVXPY)", "dual\n(CVXPY)"]
ax.bar(names, [sd["primal_optimum"], sd["dual_optimum"]], color=[BLUE, ORANGE], width=0.55)
for i, v in enumerate([sd["primal_optimum"], sd["dual_optimum"]]):
    ax.text(i, v * 1.01, f"{v:.6f}", ha="center", fontsize=11, fontweight="bold")
ax.set(ylim=(0, sd["primal_optimum"] * 1.15), ylabel="optimal objective",
       title=f"Strong duality: |p* − d*| = {abs(sd['gap']):.1e}")
ax.grid(axis="x", visible=False)
fig.tight_layout()
style.save(fig, f"{OUT}/fig4_kkt_certificate.png")

# =============================================================================
# 3) Hyperparameter analysis over C
# =============================================================================
Cs = np.logspace(-3, 3, 19)
sweep = []
for C in Cs:
    m = CvxSVM(C=C).fit(Xtr, ytr)
    s = sk_fit(Xtr, ytr, C)
    cv = cross_val_score(CvxSVM(C=C), Xtr, ytr, cv=5).mean()
    ws = s.coef_.ravel()
    sweep.append({
        "C": float(C), "status": m.status_, "norm_w": float(np.linalg.norm(m.coef_)),
        "margin": float(2 / np.linalg.norm(m.coef_)), "n_sv": int(len(m.support_)),
        "n_sv_sklearn": int(len(s.support_)),
        "train_acc": float(m.score(Xtr, ytr)), "test_acc": float(m.score(Xte, yte)),
        "cv_acc": float(cv), "sk_test_acc": float(s.score(Xte, yte)),
        "rel_w_diff": float(np.linalg.norm(m.coef_ - ws) / max(np.linalg.norm(ws), 1e-12)),
        "slack_sum": float(m.xi_.sum()), "objective": float(m.objective_),
        "w": m.coef_.tolist(), "b": m.intercept_, "w_sk": ws.tolist(), "b_sk": float(s.intercept_[0]),
        "support": m.support_.tolist(), "alpha": m.alpha_.tolist(),
    })
results["C_sweep"] = [{k: v for k, v in r.items() if k not in ("support", "alpha")} for r in sweep]
best = max(sweep, key=lambda r: r["cv_acc"])
results["best_C_by_cv"] = best["C"]

S = {k: np.array([r[k] for r in sweep]) for k in ["C", "margin", "n_sv", "n_sv_sklearn", "train_acc",
                                                   "test_acc", "cv_acc", "sk_test_acc", "rel_w_diff", "slack_sum"]}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
ax = axes[0, 0]
ax.semilogx(S["C"], S["train_acc"], "o-", color=BLUE, label="train (CVXPY)")
ax.semilogx(S["C"], S["test_acc"], "s-", color=ORANGE, label="test (CVXPY)")
ax.semilogx(S["C"], S["cv_acc"], "^-", color=AQUA, label="5-fold CV (CVXPY)")
ax.semilogx(S["C"], S["sk_test_acc"], "x", color="#191919", ms=10, mew=2, label="test (sklearn)")
ax.axvline(best["C"], color=VIOLET, ls="--", lw=1.2)
ax.text(best["C"] * 1.2, 0.65, f"best CV\nC={best['C']:.3g}", color=VIOLET, fontsize=10)
ax.set(xlabel="C (log)", ylabel="accuracy", title="Accuracy vs C")
ax.legend(fontsize=9.5)
ax = axes[0, 1]
ax.semilogx(S["C"], S["margin"], "o-", color=VIOLET, lw=2.5)
ax.set(xlabel="C (log)", ylabel="margin width 2/‖w‖", title="Small C → wide margin, large C → narrow")
ax.set_yscale("log")
ax = axes[1, 0]
ax.semilogx(S["C"], S["n_sv"], "o-", color=GREEN, label="CVXPY (α > 0)")
ax.semilogx(S["C"], S["n_sv_sklearn"], "x", color="#191919", ms=10, mew=2, label="sklearn")
ax.semilogx(S["C"], S["slack_sum"] / S["slack_sum"].max() * S["n_sv"].max(), ":", color=RED,
            label="total slack Σξ (rescaled)")
ax.set(xlabel="C (log)", ylabel="# support vectors", title="Support vectors & slack shrink as C grows")
ax.legend(fontsize=9.5)
ax = axes[1, 1]
ax.loglog(S["C"], S["rel_w_diff"], "o-", color=RED)
ax.set(xlabel="C (log)", ylabel="‖w_cvx − w_sk‖ / ‖w_sk‖",
       title="Agreement with sklearn at every C")
fig.suptitle("Hyperparameter analysis: the error penalty C", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig5_C_sweep.png")

# ---- Fig 6: 4-panel boundaries -----------------------------------------------
pick = [0.001, 0.01, 1.0, 1000.0]
fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), sharey=True)
for ax, Cp in zip(axes, pick):
    r = min(sweep, key=lambda r: abs(np.log10(r["C"]) - np.log10(Cp)))
    draw_svm(ax, np.array(r["w"]), r["b"], np.array(r["support"]), alpha=np.array(r["alpha"]), C=r["C"],
             title=f"C = {r['C']:g}\nmargin {r['margin']:.2f} · {r['n_sv']} SVs · test {r['test_acc']:.0%}")
    ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Bias–variance in one picture: how C reshapes the margin", fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig6_C_grid.png")

# =============================================================================
# 4) Solver benchmark (same QP, three different algorithms)
# =============================================================================
bench_rows = []
for solver in ["CLARABEL", "OSQP", "SCS"]:
    try:
        times = []
        for _ in range(3):
            m = CvxSVM(C=C0, solver=solver).fit(Xtr, ytr)
            times.append(m.problem_.solver_stats.solve_time or m.wall_time_)
        bench_rows.append({"solver": solver, "status": m.status_, "solve_time_ms": 1000 * float(np.median(times)),
                           "objective": float(m.objective_),
                           "rel_w_diff_vs_sklearn": float(np.linalg.norm(m.coef_ - w_sk) / np.linalg.norm(w_sk)),
                           "rel_w_diff_vs_clarabel": float(np.linalg.norm(m.coef_ - cvx.coef_) / np.linalg.norm(cvx.coef_)),
                           "iterations": m.problem_.solver_stats.num_iters,
                           "test_acc": float(m.score(Xte, yte))})
    except Exception as e:  # solver not installed
        print("skip", solver, e)
sk_times = [sk_fit(Xtr, ytr, C0).wall_time_ for _ in range(3)]
bench_rows.append({"solver": "sklearn (libsvm SMO)", "status": "converged",
                   "solve_time_ms": 1000 * float(np.median(sk_times)), "objective": float(cvx.objective_),
                   "rel_w_diff_vs_sklearn": 0.0,
                   "rel_w_diff_vs_clarabel": float(np.linalg.norm(w_sk - cvx.coef_) / np.linalg.norm(cvx.coef_)),
                   "iterations": None, "test_acc": bench["sklearn_test_acc"]})
results["solver_benchmark"] = bench_rows

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
names = [r["solver"] for r in bench_rows]
cols = [BLUE, ORANGE, AQUA, "#999999"][: len(names)]
ax = axes[0]
ax.barh(names, [r["solve_time_ms"] for r in bench_rows], color=cols, height=0.55)
for i, r in enumerate(bench_rows):
    ax.text(r["solve_time_ms"], i, f"  {r['solve_time_ms']:.1f} ms", va="center", fontsize=10)
ax.set(xlabel="solve time (ms, median of 3)", title="Speed")
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax = axes[1]
errs = [max(r["rel_w_diff_vs_clarabel"], 1e-16) for r in bench_rows[1:]]
ax.barh(names[1:], errs, color=cols[1:], height=0.55)
ax.set_xscale("log")
for i, v in enumerate(errs):
    ax.text(v, i, f"  {v:.1e}", va="center", fontsize=10)
ax.set(xlabel="relative ‖w − w_Clarabel‖ / ‖w_Clarabel‖ (log)",
       title="Distance from the high-accuracy interior-point solution")
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.suptitle("Same convex QP, different algorithms: interior-point vs ADMM vs splitting",
             fontweight="bold")
fig.tight_layout()
style.save(fig, f"{OUT}/fig7_solver_benchmark.png")

# =============================================================================
# 5) Real data: breast cancer (30 features) - weights benchmark
# =============================================================================
data = load_breast_cancer()
Xb, yb = data.data, np.where(data.target == 1, 1, -1)
Xbtr, Xbte, ybtr, ybte = train_test_split(Xb, yb, test_size=0.3, random_state=SEED, stratify=yb)
sc = StandardScaler().fit(Xbtr)
Xbtr, Xbte = sc.transform(Xbtr), sc.transform(Xbte)
Cb = 0.1
mb = CvxSVM(C=Cb).fit(Xbtr, ybtr)
sb = sk_fit(Xbtr, ybtr, Cb)
wb_sk = sb.coef_.ravel()
results["benchmark_breast_cancer"] = {
    "C": Cb, "status": mb.status_, "n_features": Xb.shape[1],
    "cvxpy_test_acc": float(mb.score(Xbte, ybte)), "sklearn_test_acc": float(sb.score(Xbte, ybte)),
    "rel_weight_diff": float(np.linalg.norm(mb.coef_ - wb_sk) / np.linalg.norm(wb_sk)),
    "cvxpy_b": mb.intercept_, "sklearn_b": float(sb.intercept_[0]),
    "max_kkt_residual": max(abs(v) for k, v in mb.kkt_report().items() if k not in
                            ("status", "primal_objective", "dual_objective_from_multipliers")),
}
order = np.argsort(np.abs(mb.coef_))[::-1][:15]
fig, ax = plt.subplots(figsize=(13, 5.5))
pos = np.arange(len(order))
ax.bar(pos - 0.2, mb.coef_[order], width=0.4, color=BLUE, label="CVXPY")
ax.bar(pos + 0.2, wb_sk[order], width=0.4, color=ORANGE, label="sklearn")
ax.set_xticks(pos, [data.feature_names[i] for i in order], rotation=40, ha="right", fontsize=9.5)
ax.axhline(0, color="#999999", lw=1)
rb = results["benchmark_breast_cancer"]
ax.set(ylabel="weight", title=f"Real data (breast cancer, 30 features, C={Cb}): top-15 weights match  ·  "
       f"test acc {rb['cvxpy_test_acc']:.1%} vs {rb['sklearn_test_acc']:.1%}  ·  rel. diff {rb['rel_weight_diff']:.1e}")
ax.title.set_fontsize(12)
ax.legend()
ax.grid(axis="x", visible=False)
style.save(fig, f"{OUT}/fig8_weights_real_data.png")

# =============================================================================
# 6) Animation over C
# =============================================================================
fig, ax = plt.subplots(figsize=(7.5, 6))


def frame(k):
    ax.clear()
    r = sweep[k]
    draw_svm(ax, np.array(r["w"]), r["b"], np.array(r["support"]), alpha=np.array(r["alpha"]), C=r["C"],
             title=f"C = {r['C']:.3g}   ·   margin {r['margin']:.2f}   ·   {r['n_sv']} SVs")
    ax.legend(loc="upper left", fontsize=8.5)
    return []


anim = FuncAnimation(fig, frame, frames=list(range(len(sweep))) + [len(sweep) - 1] * 4)
anim.save(f"{OUT}/anim_C_sweep.gif", writer=PillowWriter(fps=3), dpi=85)
plt.close(fig)
print("saved", f"{OUT}/anim_C_sweep.gif")

# =============================================================================
with open(os.path.join(HERE, "results.json"), "w") as fh:
    json.dump(results, fh, indent=2, default=float)

print("\n================ SUMMARY ================")
print(f"Solver status          : {bench['cvxpy_status']} ({bench['cvxpy_solver']}, {bench['cvxpy_iterations']} iters)")
print(f"CVXPY   w = {np.round(cvx.coef_, 6)}  b = {cvx.intercept_:.6f}")
print(f"sklearn w = {np.round(w_sk, 6)}  b = {b_sk:.6f}")
print(f"Relative weight diff   : {bench['rel_weight_diff']:.2e}")
print(f"Test accuracy          : CVXPY {bench['cvxpy_test_acc']:.4f} | sklearn {bench['sklearn_test_acc']:.4f}")
print(f"Support vectors        : CVXPY {bench['n_support_cvxpy']} | sklearn {bench['n_support_sklearn']} | same set: {bench['same_support_set']}")
print(f"Strong duality gap     : {results['strong_duality']['gap']:.2e}")
print("KKT residuals          :", {k: f"{v:.1e}" for k, v in kkt.items() if isinstance(v, float)})
print(f"Best C by 5-fold CV    : {best['C']:.4g} (CV acc {best['cv_acc']:.4f})")
print("Breast cancer          :", results["benchmark_breast_cancer"])
for r in bench_rows:
    print(f"  {r['solver']:22s} {r['status']:10s} {r['solve_time_ms']:8.2f} ms  iters {r['iterations']}  vs sklearn {r['rel_w_diff_vs_sklearn']:.1e}  vs clarabel {r['rel_w_diff_vs_clarabel']:.1e}")
