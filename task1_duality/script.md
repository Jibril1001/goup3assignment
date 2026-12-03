# Task 1 — Speaker script (≈5 minutes)

**Title: "The Shadow Problem — Duality in Convex Optimization and Machine Learning"**

Timing guide: ~40 s per slide, 7 slides. Figures are in `task1_duality/figures/`.

---

### Slide 1 — Title (0:00–0:25)

> Every optimization problem has a twin. Same data, same answer — but seen from the other side.
> Today we'll show you that twin, called the **dual**, and why machine learning quietly depends on it.
> By the end you'll see how one idea explains why SVMs only care about a handful of points, and how a solver *proves* it's finished.

### Slide 2 — Primal vs. Dual formulations (0:25–1:10)

> The **primal** is the problem we actually want to solve: minimise f₀(x) subject to constraints fᵢ(x) ≤ 0.
> The trick: instead of *forcing* the constraints, we **charge a price** for breaking them. Each constraint gets a multiplier λᵢ ≥ 0, and we form the **Lagrangian**: L(x, λ) = f₀(x) + Σ λᵢ fᵢ(x).
> Minimising the Lagrangian over x gives the **dual function** g(λ). The **dual problem** is: maximise g(λ) over λ ≥ 0.
> Two things to notice: the dual is *always* concave — even if the primal is a mess — and its variables are prices, not decisions.

*(Point at fig1: blue curve = objective, shaded band = feasible set, magenta curves = Lagrangians for different prices.)*

### Slide 3 — Weak duality (1:10–1:55)

> Here's the key fact. On the feasible set, every penalty term λᵢfᵢ(x) is ≤ 0, so the Lagrangian sits *below* the objective. That means for **any** λ ≥ 0, g(λ) ≤ p*.
> This is **weak duality**: every dual value is a lower bound on the true optimum. And it holds for *every* problem — convex or not.
> On the plot: the blue curve is g(λ). It never crosses the red line p* = 5.

### Slide 4 — Strong duality (1:55–2:45)

> The best lower bound is d* = max g(λ). The difference p* − d* is the **duality gap**.
> When the gap is zero we have **strong duality**. For convex problems this holds under a mild condition — **Slater's condition**: there exists a strictly feasible point.
> *(Point at fig3.)* Geometrically, the dual can only ever "see" the convex hull of what the problem can achieve. Left: convex problem — the supporting line touches the optimum exactly. Right: non-convex — the line can't reach into the dent, and we get a gap of 0.75.
> When strong duality holds, the **KKT conditions** become a checklist that certifies an optimum.

*(Optional: play `anim_dual_envelope.gif` — "the dual function is traced out as the lower envelope of all the Lagrangians".)*

### Slide 5 — Role in ML #1: SVMs and the kernel trick (2:45–3:35)

> The most famous use of duality in ML is the **Support Vector Machine**.
> The primal SVM searches over weights w. Its dual searches over one α per training point — and complementary slackness says αᵢ = 0 for every point that isn't on or inside the margin.
> So the dual tells us: **the model is built only from support vectors.**
> And the dual only touches the data through inner products xᵢ·xⱼ. Replace them with a kernel k(xᵢ, xⱼ) and you get non-linear classifiers in infinite-dimensional spaces — for free. That's the **kernel trick**, and it only exists because of the dual.

### Slide 6 — Role in ML #2: a certificate of optimality (3:35–4:25)

> Second, and this is the one we find most beautiful: duality tells a solver **when to stop**.
> *(Point at fig4.)* We trained an SVM with dual coordinate ascent — the algorithm inside LIBLINEAR. Blue is the primal objective coming down, orange is the dual going up. The true optimum is trapped in between.
> So the gap P − D is a **provable** bound on how far we are from optimal — no guessing. When it drops below 10⁻³, we stop.
> Other places duality shows up in ML: Lagrangian relaxation, ADMM for distributed training, Wasserstein GANs via Kantorovich duality, and constrained/fair learning.

### Slide 7 — Takeaways & bridge (4:25–5:00)

> Three things to remember:
> 1. Every problem has a dual; the dual is always concave and gives a lower bound — **weak duality**.
> 2. For convex problems with Slater's condition, the bounds meet — **strong duality** — and KKT certifies the answer.
> 3. In ML, the dual gives us sparsity, kernels, and stopping certificates.
> In the next two parts you'll see this live: our SVM dual recovers exactly the same model as the primal, and in portfolio optimisation, the dual variables turn out to be **prices** — the cost of one more unit of return.

---

## Likely Q&A

- **Why is the dual always concave?** g(λ) is a pointwise minimum of functions that are affine in λ; a minimum of affine functions is concave.
- **What is Slater's condition?** There is a point that satisfies every inequality constraint strictly (fᵢ(x) < 0) and the equality constraints. For linear constraints, plain feasibility is enough.
- **Does strong duality ever hold for non-convex problems?** Sometimes (e.g., trust-region problems, some quadratic problems via the S-lemma), but it isn't guaranteed.
- **What are KKT conditions?** Primal feasibility, dual feasibility (λ ≥ 0), complementary slackness (λᵢfᵢ(x) = 0), and stationarity (∇ₓL = 0).
