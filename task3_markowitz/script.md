# Task 3 — Speaker script (≈5–6 minutes)

**Title: "The price of a better return" — Markowitz mean-variance optimization in CVXPY**

10 slides, about 30–35 s each. Figures are in `task3_markowitz/figures/`; every number comes from `task3_markowitz/results.json`.

---

### 1 · Title
> Markowitz won a Nobel prize for one idea: don't pick the assets with the best returns, pick the portfolio with the best trade-off between return and risk. We built that model in CVXPY with an exact budget and no short selling. Tying back to Task 1, we'll show the dual variables have a real financial meaning: they are **prices**.

### 2 · The model
> w is the fraction of money in each asset. We maximise μᵀw − γ·wᵀΣw, where γ is risk aversion. The brief's two constraints are 1ᵀw = 1 (fully invested) and w ≥ 0 (no shorting). Σ is positive semidefinite, so this is a convex QP with one global optimum, and the CVXPY code is six lines.
> Inputs: illustrative long-run assumptions for 8 asset classes, with expected returns from 3.5 % to 9 %, volatilities from 5 % to 23 %, a correlation matrix, and a 2 % risk-free rate.

### 3 · Solver status & optimal weights (fig1)
> Status **optimal**: Clarabel took **7 iterations** and about 0.15 ms. Σw = 1.0000000000 and every weight is ≥ 0, so both constraints hold.
> At γ = 3: **Gov Bonds 62.8 %, US Equity 26.2 %, EM Equity 7.8 %, Corp Bonds 3.2 %**, and 0 % in the other four.
> Expected return **5.01 %**, volatility **6.05 %**, Sharpe **0.50**.
> Our extra is risk contribution: bonds hold 63 % of the money but only about 20 % of the risk, while US equity is 26 % of the money but 56 % of the risk. Weights are not the same as risk.

### 4 · Efficient frontier (fig2)
> We re-solved the model as *min variance subject to a target return*, 60 times. Every solve returned optimal, and together they trace the frontier.
> The blue cloud is **20,000 random portfolios**. None gets above the frontier.
> The capital market line from the 2 % risk-free rate touches the frontier at the **max-Sharpe portfolio** (4.54 % return, 4.93 % risk, Sharpe 0.516). We found it exactly with a convex reformulation, not by searching.

### 5 · Allocation along the frontier (fig3)
> Moving right means accepting more risk. At first we hold almost all government bonds, then corporate bonds and US equity take over, and at the top 100 % goes into EM equity, the highest-return asset. International equity, real estate and gold never appear, because other assets dominate them.

### 6 · Risk aversion γ (fig7)
> We tried 40 values of γ, and every solve returned optimal. Return and risk both fall as γ rises. The Sharpe ratio **peaks near γ ≈ 5**, so both very aggressive and very cautious investors get worse risk-adjusted returns. More risk-averse investors also hold more assets: diversification falls straight out of the maths.

### 7 · The price of long-only (fig4)
> We dropped w ≥ 0, kept only the budget, and re-traced the frontier. The short-selling frontier sits above and to the left of ours. At low risk the two barely differ; at high risk the gap widens, and shorting can even beat the best single asset. The shaded area is the risk you pay for "no short selling".

### 8 · Dual variables are prices (fig5)
> When CVXPY solves the min-variance problem, it also returns λ, the dual variable on the return constraint. Sensitivity theory says λ = d(variance)/d(target return): the **price, in variance, of one more unit of return**.
> Left: tangent lines with slope λ touch the frontier. Right: CVXPY's λ and our finite-difference slope agree to within **0.8 %**. The price explodes near the top, because the last bit of return is very expensive.
> The long-only constraints have prices too. At γ = 3, real estate has the largest one, which is why it gets zero weight.

### 9 · Stress test (fig6)
> Expected returns are hard to estimate. We added 1.5 % noise to μ and re-solved 300 times. Plain Markowitz weights swing wildly, with bonds anywhere from 0 to over 90 % (average std **14.0 %**). This is the classic "error-maximisation" problem.
> One extra convex constraint, a 35 % cap per asset, cuts the average std to **9.2 %**. Shrinkage, robust optimisation and Black–Litterman go further.

### 10 · Takeaways
> 1. Six lines of CVXPY enforce the exact budget and long-only constraints, and all 100+ solves returned optimal.
> 2. There's no single best portfolio, only a trade-off. The frontier beats every random portfolio, and γ chooses where you sit on it.
> 3. The thread through all three tasks: **dual variables are prices**. In the SVM they told us which points matter; here they tell us what extra return costs in risk.

---

## Likely Q&A
- **Where do the inputs come from?** They're illustrative long-run assumptions, hard-coded at the top of `markowitz.py`. To use real data, estimate μ and Σ from price history (e.g. annualised mean and covariance of monthly returns) and replace `MU`, `VOL` and `CORR`.
- **How is max-Sharpe convex?** Sharpe is a ratio, so it isn't concave. Substitute y = w / ((μ − r_f)ᵀw), then minimise yᵀΣy s.t. (μ − r_f)ᵀy = 1, y ≥ 0, and recover w = y / 1ᵀy.
- **Why does γ = 3 hold so many bonds?** With these inputs bonds have low volatility and negative correlation with equities, so they are an efficient hedge. A lower γ shifts the portfolio toward equities (see fig3/fig7).
- **Is variance the right risk measure?** It's the classic choice. CVaR or drawdown constraints are also convex and drop straight into CVXPY.
