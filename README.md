# Duality at Work

**Group 3: convex optimization in machine learning and finance, built with CVXPY.**

One idea connects all three tasks: **duality**. Task 1 explains it. Task 2 uses it to *prove* our SVM is optimal. Task 3 reads the dual variables as *prices* on a portfolio's constraints.

| Task | What we built | Beyond the brief |
|---|---|---|
| **1 · Duality** | 5-minute talk: primal vs. dual, weak vs. strong duality, role in ML | Animated dual function · geometric picture of the duality gap · live **duality-gap stopping certificate** while training an SVM |
| **2 · Soft-margin SVM** | Primal QP in CVXPY, benchmarked against `sklearn.svm.SVC(kernel="linear")` | Dual QP solved too (**strong duality verified**, gap ≈ 10⁻⁸) · full **KKT certificate** · interior-point convergence trace · 3-solver benchmark · sklearn-compatible estimator (works with `cross_val_score`) · real 30-feature dataset · animated C sweep |
| **3 · Markowitz** | Mean-variance model with exact budget + long-only constraints | Efficient frontier vs. 20,000 random portfolios · max-Sharpe portfolio via convex reformulation · **dual variables = slope of the frontier** · risk contributions · price of long-only · estimation-error stress test |

## Presentation materials

Each task folder has `figures/` (every chart, plus GIFs for Tasks 1 and 2) and `script.md`, a speaker script with timing and likely Q&A.

The slide decks are hosted online, with speaker notes built in. Each can be exported as PPTX or PDF from the Share menu:

- Task 1: Duality in Convex Optimization (7 slides)
- Task 2: Soft-Margin SVM in CVXPY (10 slides)
- Task 3: Markowitz Portfolio Optimization (10 slides)

---

## Headline results

**Task 2: CVXPY vs. scikit-learn (C = 1, 300-point 2-D dataset)**

| | CVXPY (Clarabel) | scikit-learn |
|---|---|---|
| Status | `optimal` in 10 interior-point iterations | converged |
| w | [1.909126, 1.064002] | [1.909125, 1.064002] |
| b | −0.029194 | −0.029194 |
| Test accuracy | 90.0 % | 90.0 % |
| Support vectors | 60 | 60 (identical set) |

- Relative weight difference: **2.5 × 10⁻⁷**
- Primal optimum minus dual optimum: **2.4 × 10⁻⁸**
- All KKT residuals are ≤ 10⁻⁷
- Breast-cancer dataset (30 features, C = 0.1): both reach 97.1 % test accuracy, with weight difference 5.3 × 10⁻⁷

**Task 3: Markowitz, risk aversion γ = 3** (status `optimal`, solved by Clarabel)

| US Eq | Intl Eq | EM Eq | Gov Bonds | Corp Bonds | Real Estate | Gold | Commodities |
|---|---|---|---|---|---|---|---|
| 26.2 % | 0 % | 7.8 % | 62.8 % | 3.2 % | 0 % | 0 % | 0 % |

- Expected return **5.01 %**, volatility **6.05 %**, Sharpe **0.50**
- Weights sum to exactly 1, and none is negative
- The max-Sharpe portfolio reaches Sharpe 0.516
- The dual variable on the return constraint matches the frontier's numerical slope to within 0.8 %

---

## Repository layout

```
.
├── common/style.py              # shared plot style and colour palette
├── task1_duality/
│   ├── duality_visuals.py       # generates all Task 1 figures + GIF
│   ├── script.md                # 5-minute speaker script + Q&A prep
│   └── figures/
├── task2_svm/
│   ├── svm_cvxpy.py             # model, benchmark, verification, C sweep, plots
│   ├── results.json             # every number quoted in the slides
│   ├── script.md
│   └── figures/
├── task3_markowitz/
│   ├── markowitz.py             # model, frontier, duals, robustness, plots
│   ├── results.json
│   ├── script.md
│   └── figures/
└── requirements.txt
```

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python task1_duality/duality_visuals.py     # ~10 s
python task2_svm/svm_cvxpy.py               # ~1 min (C sweep + 5-fold CV)
python task3_markowitz/markowitz.py         # ~20 s
```

Each script regenerates its `figures/` folder; Tasks 2 and 3 also write `results.json`. The runs are deterministic, with fixed seeds.

## The models

**Soft-margin SVM (primal):**

$$\min_{w,b,\xi}\ \tfrac12\|w\|^2 + C\sum_i \xi_i \quad \text{s.t.}\quad y_i(w^\top x_i + b) \ge 1-\xi_i,\ \ \xi_i \ge 0$$

**SVM dual (used for verification):**

$$\max_{\alpha}\ \sum_i \alpha_i - \tfrac12\Big\|\sum_i \alpha_i y_i x_i\Big\|^2 \quad \text{s.t.}\quad 0 \le \alpha_i \le C,\ \ \sum_i \alpha_i y_i = 0$$

**Markowitz:**

$$\max_w\ \mu^\top w - \gamma\, w^\top \Sigma w \quad \text{s.t.}\quad \mathbf 1^\top w = 1,\ \ w \ge 0$$

**Max-Sharpe portfolio (convex reformulation):**

$$\min_y\ y^\top\Sigma y \ \text{ s.t. } (\mu - r_f)^\top y = 1,\ y \ge 0, \quad w = y/\mathbf 1^\top y$$

## Notes on data

- **Task 2:** a synthetic 2-D dataset (`make_blobs`, seed 42) for the plots, plus scikit-learn's built-in Wisconsin breast-cancer dataset. Nothing is downloaded.
- **Task 3:** illustrative long-run assumptions for 8 asset classes (expected returns, volatilities, correlations). They are hard-coded at the top of `markowitz.py`; to use real data, replace `MU`, `VOL` and `CORR` with estimates from price history.

## References

- Boyd & Vandenberghe, *Convex Optimization*, Ch. 5 (Duality). Example 5.1.5 is the toy problem in Task 1.
- Hsieh et al. (2008), *A Dual Coordinate Descent Method for Large-scale Linear SVM*. This is the algorithm behind Task 1's certificate plot.
- Markowitz (1952), *Portfolio Selection*, Journal of Finance.
- Diamond & Boyd (2016), *CVXPY: A Python-Embedded Modeling Language for Convex Optimization*.
# goup3assignment
