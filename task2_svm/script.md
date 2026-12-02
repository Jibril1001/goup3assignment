# Task 2 — Speaker script (≈5–6 minutes)

**Title: "Same answer, proven" — Soft-margin SVM as a convex QP in CVXPY**

10 slides, about 30–35 s each. Figures are in `task2_svm/figures/`; every number comes from `task2_svm/results.json`.

---

### 1 · Title
> In Task 1 we said strong duality lets a solver *prove* it is finished. Here we put that to work. We wrote the soft-margin SVM ourselves as a convex QP in CVXPY and compared it against scikit-learn. We didn't just eyeball the result: we certified it with the KKT conditions and by solving the dual as well.

### 2 · The model
> We minimise ½‖w‖², which maximises the margin, plus C times the total slack. Each ξᵢ measures how badly point i violates the margin, and C is the price of a violation. The objective is a convex quadratic and the constraints are linear, so this is a convex QP: any local optimum is global.
> The CVXPY code reads like the maths. The last line is the nice part: after solving, CVXPY hands us the dual variables α for free. We wrapped it as a scikit-learn estimator (`CvxSVM`), so `cross_val_score` works out of the box.

### 3 · Benchmark results (C = 1)
> On a 300-point dataset with a 70/30 split, our weights and scikit-learn's differ by **2.5 × 10⁻⁷** (relative). Both models reach **90.0 %** test accuracy, pick the **same 60 support vectors**, and agree on **100 %** of test predictions.
> w = [1.909126, 1.064002] vs [1.909125, 1.064002]; b = −0.029194 in both.

### 4 · Decision boundaries (fig1)
> The two plots are visually identical. Our overlay (fig2) shows the lines lie exactly on top of each other. CVXPY also lets us split the support vectors using α: **3** lie exactly on the margin (0 < α < C), and **57** are inside it or misclassified (α = C). Every other point has α = 0 and doesn't affect the model.

### 5 · Convergence ① solver trace (fig3)
> We captured Clarabel's own iteration log. Clarabel is an interior-point method that tracks a primal cost and a dual cost at every step, which is Task 1's idea in action. Both converge to the optimum, and the duality gap and residuals cross the **10⁻⁸** tolerance after **10 iterations**. That's why the status is `optimal`.

### 6 · Convergence ② KKT + strong duality (fig4)
> We don't just trust the status flag. We recompute every KKT condition ourselves: stationarity, primal and dual feasibility, and both complementary-slackness conditions. All are **≤ 10⁻⁷**.
> Then we write the **dual QP** in CVXPY and solve it separately. The two optimal values agree to **2.4 × 10⁻⁸**: strong duality, verified numerically. Our α's match scikit-learn's to about 10⁻⁶.

### 7 · Hyperparameter C (fig5)
> We swept 19 values of C from 10⁻³ to 10³. At each one we solved CVXPY and scikit-learn and ran 5-fold CV.
> **Small C:** violations are cheap, so the margin is huge (10.3) and all 210 training points are support vectors. CV collapses to 41 %: the model underfits.
> **Large C:** the margin narrows to 0.83 with 55 SVs, but accuracy stays flat at about 90 %, so fitting harder buys nothing.
> CV picks **C ≈ 0.02**. scikit-learn matches us at every C; the small drift at large C comes from sklearn's stopping tolerance.

### 8 · Boundaries across C (fig6, optional GIF `anim_C_sweep.gif`)
> The same story in pictures. At C = 0.001 every point is a support vector; at C = 1000 only the 55 hardest points still matter. Test accuracy is 90 % in all four, so the class overlap is irreducible. That's why the simpler, wider margin wins.

### 9 · Beyond the brief (fig7 + fig8)
> **Left:** the same QP solved by three different algorithms: interior-point (Clarabel), ADMM (OSQP) and splitting (SCS). All agree to 10⁻⁸, and Clarabel takes about 2–3 ms, on par with libsvm.
> **Right:** the same benchmark on the real breast-cancer dataset (30 features, C = 0.1). Both models reach 97.1 %, and the weights match to 5.3 × 10⁻⁷.

### 10 · Takeaways
> 1. Our convex QP gives exactly scikit-learn's model, to 7 digits.
> 2. We proved optimality three ways: solver trace, KKT conditions, and an independently solved dual.
> 3. C controls the bias–variance trade-off: too small underfits, and beyond about 0.02 a narrower margin buys no accuracy.

---

## Likely Q&A
- **Why do the weights differ at all?** Each solver stops at a tolerance. scikit-learn uses `tol = 1e-6` (we set it), and Clarabel reaches about 10⁻⁸. Our difference sits at sklearn's tolerance level.
- **Why not use `LinearSVC`?** It uses squared hinge loss and penalises the bias by default, so it solves a *different* problem. `SVC(kernel="linear")` solves exactly our QP.
- **How are support vectors defined?** A point with αᵢ > 10⁻⁵·C. The set matches sklearn's `support_` exactly.
- **Could this scale?** A generic QP solver is O(n³) in the worst case. For millions of points, dual coordinate descent (LIBLINEAR, the method shown in Task 1) or SGD is the right choice.
