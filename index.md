---
layout: default
title: "Calibrating the Kullback–Leibler radius in robust expected information gain"
---

# Calibrating the Kullback–Leibler radius in robust expected information gain

*Data Mining (16:960:588), Fall 2026 · research question Q01 · Darshesh Dave*

> **In one paragraph.** Robust expected information gain (EIG) ranks experiments by their *worst case* over priors inside a KL ball of radius $$\varepsilon$$. The original paper leaves $$\varepsilon$$ open. I tested two rules that set $$\varepsilon$$ *after* the data are in, using only nominal simulations: a **discrepancy rule** (Rule B) that matches the robustness penalty to the estimator's own sampling gap, and a **validated rule** (Rule A) that spends half the outer samples on validation. On two 40-design toy models, Rule B beats $$\varepsilon=0$$ by about 0.03–0.14 nats at small budgets, is statistically indistinguishable from it at large budgets, and its radius shrinks about fourfold per doubling of the budget. It does **not** beat the best fixed radius (0.1) at small budgets, and I have no consistency proof. This post also records what failed along the way and how I used AI.

**Contents:** [1. The question](#1-the-question) · [2. Why it is hard](#2-why-it-is-hard) · [3. Methods](#3-methods) · [4. Results](#4-results) · [5. How I used AI](#5-how-i-used-ai) · [6. Discussion and limits](#6-discussion-and-limits) · [7. Code and reproduction](#7-code-and-reproduction) · [References](#references)

---

## 1. The question

**Setting.** In Bayesian experimental design we choose an experiment $$\xi$$ (a sensor placement, a dose, …) to maximize the expected information gain about parameters $$\theta$$:

$$U(\xi)=\mathbb{E}_{\theta,\,y\mid\xi}\big[g(\theta,y;\xi)\big],\qquad g(\theta,y;\xi)=\log p(y\mid\theta,\xi)-\log p(y\mid\xi).$$

We almost never have $$U$$ in closed form. We estimate it by Monte Carlo, and the estimate is noisy, especially when each evaluation of the forward model is expensive and the budget is small.

**Robust EIG.** Go and Isaac (2022) make the ranking cautious. Instead of the nominal value $$U(\xi)$$ they score a design by its worst case over a set of distributions within KL distance $$\varepsilon$$ of the nominal one. On a sample of scores $$g_1,\dots,g_n$$ the robust value has the standard KL dual form

$$I_\varepsilon(\xi)\;=\;\sup_{\lambda>0}\Big[-\lambda\log\frac1n\sum_{i=1}^n e^{-g_i/\lambda}\;-\;\lambda\,\varepsilon\Big]\;=\;\min_{q:\ \mathrm{KL}(q\|\mathrm{unif})\le\varepsilon}\ \sum_i q_i g_i .$$

(I apply the dual to the per-sample scores; see the paper for the exact ambiguity set it uses. I did not re-derive its choice of set.) At $$\varepsilon=0$$ this is the ordinary Monte Carlo EIG.

**What is open.** The paper treats $$\varepsilon$$ as a user-chosen knob and hints that it should be matched to the sampling error of the EIG estimator. Q01 asks for a concrete rule, chosen *a posteriori*, that

1. uses only nominal simulations: no samples from an "actual" prior, no exact EIGs, no true optimal design;
2. behaves sensibly as the budget grows; and
3. yields designs with higher **true nominal EIG** than $$\varepsilon=0$$ or a prespecified $$\varepsilon$$ at equal total model-evaluation budget, on a non-degenerate class of problems.

**Related work, as far as I checked.** Foster et al. (2020) study variational estimators (VNMC and ACE) that bound EIG from above and below, but only in expectation, not run by run. I use the same idea in a simple form below: a nested Monte Carlo (NMC) estimator with independent inner draws, which tends to overestimate, and a contrastive estimator whose inner set includes the outer sample, which tends to underestimate. Abdulsamad et al. (2026) study a maximin robust design, a different objective with its own tuning knob. The survey of Huan, Jagalur and Marzouk (2024) lists the radius as open. I did not do an exhaustive literature search, so "open" means open as of the problem statement (September 2026).

## 2. Why it is hard

Three difficulties shaped the project.

**(a) Near-ties plus noise make the winner a coin flip.** Many designs have almost the same EIG (Figure 1). With few samples the noisy winner is often not the true winner, and the estimator is also *biased upward* in a design-dependent way (the NMC bias grows as likelihoods get sharper), which can favor designs with sharp likelihoods. So noise does not just shuffle the ranking, it can push it in a particular direction.

![True EIG of the 40 designs in each model](assets/fig1_true_eig.png)
*Figure 1. True EIG (by quadrature) of the 40 designs per model; star = best design. Truth is used only to score regret. No rule sees it.*

**(b) The robust value cannot choose its own radius.** $$I_\varepsilon$$ never increases in $$\varepsilon$$, so maximizing it jointly over $$\varepsilon$$ and the design always returns $$\varepsilon=0$$. Any rule must use a criterion from outside the robust value.

**(c) A heuristic, not a theorem.** For small $$\varepsilon$$,

$$I_\varepsilon \approx I-\sqrt{2\,\varepsilon\,\mathrm{Var}(g)},$$

so the penalty grows like $$\sqrt\varepsilon$$ and with the spread of the scores. I use this only as intuition. I did not prove it, and Section 4 shows where it stops being accurate.

## 3. Methods

### 3.1 Test problems

Prior $$\theta\sim N(0,1)$$; observation $$y=f(\theta;\xi)+N(0,0.15^2)$$; 40 discrete designs $$\xi=(\text{location},\text{width})$$ per model (8 locations × 5 widths).

| model | $$f(\theta;\text{loc},w)$$ | locations | widths |
|---|---|---|---|
| bump sensor | $$\exp\!\big(-(\theta-\text{loc})^2/(2w^2)\big)$$ | 8 points in [0, 2.5] | 0.3, 0.5, 0.8, 1.2, 2.0 |
| sigmoid dose-response | $$1/(1+e^{-(\theta-\text{loc})/w})$$ | 8 points in [−1.5, 1.5] | 0.1, 0.25, 0.5, 1.0, 2.0 |

The true EIG of every design is computed by one-dimensional quadrature and is used **only** to report regret,

$$\text{regret}=\max_\xi U(\xi)-U(\hat\xi).$$

### 3.2 Budget and estimators

For each design a run draws $$n_0$$ outer pairs $$(\theta_i,y_i)$$ and an independent pool of $$n_0$$ inner draws $$\theta'_j$$, and evaluates the $$n_0\times n_0$$ likelihood matrix $$p(y_i\mid\theta'_j)$$. **Every method uses exactly this matrix**, so all methods have the same budget and the same samples. Two sets of scores come from it:

$$g^{\text{high}}_i=\log p(y_i\mid\theta_i)-\log\tfrac1{n_0}\sum_j p(y_i\mid\theta'_j)\qquad\text{(NMC, independent inner draws; tends high)}$$

$$g^{\text{low}}_i=\log p(y_i\mid\theta_i)-\log\tfrac{1}{n_0+1}\Big(p(y_i\mid\theta_i)+\sum_j p(y_i\mid\theta'_j)\Big)\qquad\text{(contrastive, inner set includes }\theta_i\text{; tends low)}$$

All robust values $$I_\varepsilon$$ are computed from $$g^{\text{high}}$$. I solve the dual by bisection on the tilt $$\mu=1/\lambda$$ (the KL of the tilted weights is monotone in $$\mu$$).

### 3.3 The rules

**Baselines.** $$\varepsilon=0$$, and prespecified $$\varepsilon=0.1$$ and $$\varepsilon=1$$. Pick $$\hat\xi=\arg\max_\xi I_\varepsilon(\xi)$$.

**Rule B (discrepancy).** The two estimators tend to bracket the truth (in expectation, not run by run), so their gap is a measure of sampling error. Take the smallest $$\varepsilon$$ on a grid whose *average penalty* equals the *average gap*:

$$\hat\varepsilon_B=\min\Big\{\varepsilon\in\mathcal E:\ \tfrac1{|\Xi|}\sum_{\xi}\big(I_0(\xi)-I_\varepsilon(\xi)\big)\ \ge\ \tfrac1{|\Xi|}\sum_\xi\big(\bar g^{\text{high}}(\xi)-\bar g^{\text{low}}(\xi)\big)\Big\},\qquad \hat\xi_B=\arg\max_\xi I_{\hat\varepsilon_B}(\xi).$$

The grid is $$\mathcal E=\{0\}\cup\{10^{-4},\,10^{-3.75},\dots,10^{0}\}$$ (four points per decade). It costs **no extra simulations**.

```python
# pseudocode; the working version is in reig_rule.py
def choose_rule_B(g_high, g_low, grid):
    V = robust_value(g_high, grid)                    # (runs, designs, eps)
    penalty = (V[..., :1] - V).mean(designs)          # average penalty for each eps
    gap = (g_high.mean(samples) - g_low.mean(samples)).mean(designs)
    eps = smallest grid value with penalty >= gap
    return argmax over designs of V[..., eps], eps
```

**Rule A (validated).** The outer samples are split in half (same inner pool). The first half proposes the design $$d(\varepsilon)=\arg\max_\xi I_\varepsilon(\xi)$$ for every $$\varepsilon$$ on the grid; the second half scores each proposed design with $$\varepsilon=0$$, and the best-scoring $$\varepsilon$$ wins. Rule A pays half its outer samples for validation.

### 3.4 Protocol

$$n_0\in\{8,16,32,64,128\}$$ (so $$n_0^2$$ likelihood evaluations per design), 300 independent replications per budget and model, regret as the metric, and **paired** comparison with $$\varepsilon=0$$ on the same samples. Standard errors are for the paired difference.

## 4. Results

### 4.1 Regret against budget

![Mean regret versus budget](assets/fig2_regret.png)
*Figure 2. Mean regret (nats, log scale) versus samples per design. Lower is better.*

| model | method | n0 = 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| bump | ε = 0 | 0.280 | 0.298 | 0.155 | 0.050 | 0.022 |
| bump | fixed ε = 0.1 | 0.158 | 0.067 | 0.039 | 0.037 | 0.025 |
| bump | fixed ε = 1 | 0.079 | 0.078 | 0.066 | 0.101 | 0.201 |
| bump | Rule A (validated) | 0.160 | 0.128 | 0.083 | 0.056 | 0.031 |
| bump | **Rule B (discrepancy)** | 0.187 | 0.156 | 0.087 | 0.041 | 0.022 |
| sigmoid | ε = 0 | 0.331 | 0.297 | 0.138 | 0.041 | 0.021 |
| sigmoid | fixed ε = 0.1 | 0.190 | 0.079 | 0.047 | 0.033 | 0.029 |
| sigmoid | fixed ε = 1 | 0.101 | 0.069 | 0.077 | 0.077 | 0.100 |
| sigmoid | Rule A (validated) | 0.177 | 0.145 | 0.082 | 0.042 | 0.033 |
| sigmoid | **Rule B (discrepancy)** | 0.226 | 0.190 | 0.106 | 0.037 | 0.021 |

### 4.2 Paired gain over ε = 0

![Paired gain over eps = 0](assets/fig3_gain.png)
*Figure 3. Paired gain over ε = 0 (positive is better), mean ± standard error.*

| model | method | n0 = 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| bump | fixed ε = 0.1 | +0.122 ± 0.012 | +0.231 ± 0.014 | +0.116 ± 0.012 | +0.013 ± 0.005 | −0.004 ± 0.002 |
| bump | fixed ε = 1 | +0.201 ± 0.013 | +0.219 ± 0.014 | +0.089 ± 0.012 | −0.051 ± 0.009 | −0.180 ± 0.015 |
| bump | Rule A | +0.120 ± 0.012 | +0.170 ± 0.014 | +0.072 ± 0.011 | −0.005 ± 0.005 | −0.010 ± 0.002 |
| bump | **Rule B** | +0.093 ± 0.011 | +0.142 ± 0.013 | +0.068 ± 0.010 | +0.010 ± 0.004 | −0.000 ± 0.000 |
| sigmoid | fixed ε = 0.1 | +0.141 ± 0.012 | +0.218 ± 0.012 | +0.091 ± 0.010 | +0.007 ± 0.004 | −0.008 ± 0.002 |
| sigmoid | fixed ε = 1 | +0.230 ± 0.011 | +0.228 ± 0.012 | +0.061 ± 0.011 | −0.036 ± 0.007 | −0.080 ± 0.007 |
| sigmoid | Rule A | +0.154 ± 0.012 | +0.152 ± 0.012 | +0.056 ± 0.009 | −0.001 ± 0.004 | −0.012 ± 0.002 |
| sigmoid | **Rule B** | +0.105 ± 0.010 | +0.107 ± 0.010 | +0.032 ± 0.007 | +0.004 ± 0.002 | −0.000 ± 0.000 |

What the numbers show:

* **Rule B improves on ε = 0 at small budgets**, by about +0.09 to +0.14 nats at $$n_0\le16$$ and +0.03 to +0.07 at $$n_0=32$$, in both models. At $$n_0=64$$ the gain is small (+0.010 ± 0.004 bump, +0.004 ± 0.002 sigmoid), and at $$n_0=128$$ it is indistinguishable from zero. It is never significantly worse than $$\varepsilon=0$$.
* **A prespecified ε = 1 is harmful at large budgets** (−0.18 nats in the bump model at $$n_0=128$$): once sampling error is small, a wide ball only penalizes good designs with high score variance.
* **A prespecified ε = 0.1 is better than Rule B at $$n_0\le32$$**, and slightly worse than $$\varepsilon=0$$ at $$n_0=128$$ where Rule B ties it. A user would not know in advance that 0.1 is the right value, but this is a real limit of the rule: **Rule B does not find the best radius, it finds a safe one.**
* **Rule A helps at small budgets but is slightly worse than ε = 0 at $$n_0=128$$** (about −0.01 nats). Its chosen radius does not collapse to zero (next section), and its two halves share one inner pool, so the validation is not fully independent.

### 4.3 The radius tracks the sampling error

![Average chosen eps versus budget](assets/fig4_eps.png)
*Figure 4. Average ε chosen by each rule. Rule B values are the ones reported in this post; Rule A values are from a re-run of `reig_rule.py`.*

| model | n0 = 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| bump | 0.0670 | 0.0165 | 0.0041 | 0.0009 | 0.0002 |
| sigmoid | 0.0587 | 0.0140 | 0.0029 | 0.0006 | 0.0002 |

*Average ε chosen by Rule B.* It falls roughly fourfold per doubling of $$n_0$$: hedging when data are thin, almost none when data are plentiful. Rule A's radius stays much larger and shrinks only slowly (in my re-run roughly 0.05–0.2 across budgets, against 0.0002 for Rule B at $$n_0=128$$).

### 4.4 Checking the mechanism

If Rule B works because it matches the penalty to the sampling gap, three things should be visible. I checked them with a separate diagnostic script (`diagnostics.py`; 300 replications per budget).

![Penalty curve versus eps with sampling gap](assets/fig5_penalty_vs_gap.png)
*Figure 5. Average penalty $$\tfrac1{|\Xi|}\sum_\xi(I_0-I_\varepsilon)$$ against ε (solid), and the average gap between the NMC and contrastive estimators (dotted). Dots mark where they cross, i.e. Rule B's radius (on a continuous grid).*

1. **The penalty is ∝ √ε** over several decades of ε (curves parallel to the dashed line), flattening only as ε approaches 1. This supports the small-ε expansion in practice.
2. **The sampling gap shrinks about 2.2× per doubling of $$n_0$$** (bump: 0.303, 0.134, 0.063, 0.028, 0.013 nats from $$n_0=8$$ to 128). Since the penalty goes like $$\sqrt\varepsilon$$, matching it to the gap makes $$\varepsilon\propto\text{gap}^2$$, i.e. a fall of about 4–5× per doubling, as Figure 4 shows.
3. **…but the quadratic formula is not accurate at small budgets.** The small-ε heuristic with the measured gap and score variance, $$\text{gap}^2/(2\,\mathrm{Var}\,g)$$, predicts $$\varepsilon\approx0.016$$ at $$n_0=8$$ (bump), while Rule B actually picks 0.067. At $$n_0=128$$ it predicts 0.00015 against 0.0002 chosen. So the intuition is good for large budgets and underestimates the radius when $$\varepsilon$$ is no longer small. This is one reason I describe the expansion as a heuristic.

## 5. How I used AI

**Tools and workflow.** I used an AI chat assistant (with code execution) to read the papers, derive the KL dual, write simulation and quadrature code, and draft tables and figures. I did not build autonomous agents. I worked in a loop:

| step | what it looked like here |
|---|---|
| 1. Generate | Ask the assistant for the source papers, a derivation of the KL dual, and simulation code. |
| 2. Evaluate | Run the script; compare estimators with the quadrature truth; read regret per method. |
| 3. Feedback | Read what failed: no design change, wrong question, a rule that peeked at the answer. |
| 4. Refine | New models, rebuilt rules, extended ε grid, second model, full rebuild. |
| 5. Verify | Rerun from scratch; 300 paired replications; truth used only for scoring. |

**What the assistant got wrong, and what I changed.**

* *A toy model where ε never mattered.* My first model (linear-Gaussian) never changed the chosen design when ε changed. I switched to sensor-style models with near-tied designs.
* *The wrong question.* The assistant suggested studying a misspecified prior. The problem asks for nominal EIG, so I dropped that reading.
* *A rule that peeked.* An early rule picked ε using the scenario results. I rebuilt both rules to use only nominal simulations.
* *Lost numbers.* My first script and its numbers were lost, and those results showed larger gains. I rebuilt everything from scratch on December 13 and report **only** the rebuilt results, which are smaller.

**Reliability checks.** Truth used only for scoring; equal budgets for every method; paired comparisons; results trusted only when both models agree; the small-ε expansion treated as a heuristic and tested in Section 4.4 rather than assumed.

**Lesson.** The assistant is fast at generating and answers confidently, including when it answers the wrong question. The checks above were where the research happened.

## 6. Discussion and limits

**What I can claim from these runs.**

* Rule B beats ε = 0 at $$n_0\le32$$ (+0.03 to +0.14 nats) in both models, and is not significantly worse at $$n_0=64,128$$.
* A prespecified ε = 1 is harmful at $$n_0\ge64$$.
* Rule B's radius falls about 4× per doubling of $$n_0$$, tracking a sampling gap that falls about 2.2× per doubling.

**What I cannot claim.**

* **No proof** that Rule B is consistent. I only observe that its ε falls and its regret tracks ε = 0 as $$n_0$$ grows.
* **It does not beat the best fixed radius.** ε = 0.1 did better at $$n_0\le32$$, and I do not have a way to find that value without peeking.
* **Narrow test bed:** two model families, scalar θ, 40 discrete designs each. No continuous designs, heavier tails, other estimators or real data.
* Rule A's halves share one inner pool, so it is not a fully independent validation; a cleaner version would cost more evaluations.
* The small-ε expansion is a heuristic, and Section 4.4 shows it is off by a factor of about four at $$n_0=8$$.

**Why Rule B may work.** The gap between a high-biased and a low-biased estimator of the same quantity is a free, per-run proxy for how much the argmax can be trusted. Penalizing by about that much removes designs whose advantage is within the sampling error. It also fails gracefully: as the gap vanishes, ε vanishes and the method reduces to the nominal one.

**Next steps.** Prove consistency (or find a counterexample); try continuous designs and heavier tails; compare against a *tuned* fixed radius; and build a confidence statement out of the two estimators (for example, a certificate that the chosen design is within the gap of the best).

## 7. Code and reproduction

Everything is in this repository.

| file | purpose |
|---|---|
| [`reig_rule.py`](reig_rule.py) | simulation, estimators, robust value, Rules A and B, baselines; writes the CSVs in `data/` (about 2 minutes, numpy, scipy, pandas) |
| [`diagnostics.py`](diagnostics.py) | gap and penalty diagnostics for Section 4.4 |
| [`make_figures.py`](make_figures.py) | regenerates the figures in `assets/` |
| [`data/`](data/) | CSVs of runs, regret, paired gains, chosen ε, true EIGs, and the tables as printed in this post |

```bash
pip install numpy scipy pandas matplotlib
python reig_rule.py        # writes data/*.csv  (add --quick for a 30-replication smoke test)
python diagnostics.py
python make_figures.py
```

**Reproduction check.** The tables in this post are the numbers I reported (`data/reported_tables.csv`). Because Monte Carlo results depend on the random stream, re-running `reig_rule.py` with its fixed seed gives slightly different numbers. They agree with the printed tables within Monte Carlo error: across all 50 regret cells the mean absolute difference is 0.64 combined standard errors, the largest is 2.1, and Rule B's average radius is 0.069 / 0.017 / 0.0040 / 0.0010 / 0.0002 (bump) against the reported 0.067 / 0.0165 / 0.0041 / 0.0009 / 0.0002. See `REPRODUCTION.md` for the full comparison. Every qualitative conclusion above holds in the re-run.

## References

1. Go, J. and Isaac, T. (2022). *Robust expected information gain for optimal Bayesian experimental design using ambiguity sets.* UAI, PMLR 180:728–737.
2. Foster, A., Jankowiak, M., O'Meara, M., Teh, Y. W. and Rainforth, T. (2020). *A unified stochastic gradient approach to designing Bayesian-optimal experiments.* AISTATS, PMLR 108.
3. Abdulsamad, H. et al. (2026). *Maximin robust Bayesian experimental design.* arXiv:2603.14094.
4. Huan, X., Jagalur, M. and Marzouk, Y. (2024). *Optimal experimental design: formulations and computations.* Acta Numerica 33.

*AI disclosure: an AI assistant helped with derivations, code, analysis and drafting. I chose the question, checked the results, and decided what to claim.*
