#!/usr/bin/env python3
"""
Q01: calibrating the KL radius in robust expected information gain (EIG).

Run:  python reig_rule.py            (numpy + pandas; a few minutes on a laptop)
      python reig_rule.py --quick    (30 replications, for a smoke test)

Writes into ./data:
  rule_runs.csv         one row per (model, n0, replication, method): chosen design, regret, chosen eps
  rule_regret.csv       mean regret per (model, method, n0)
  rule_paired_gain.csv  paired gain over eps = 0 (mean, standard error)
  rule_eps.csv          mean eps chosen by Rules A and B
  true_eig_<model>.csv  true EIG of the 40 designs (quadrature)

What is simulated
-----------------
Prior theta ~ N(0,1); observation y = f(theta; design) + N(0, 0.15^2); 40 discrete designs
(8 locations x 5 widths) per forward model.
    bump    : f = exp(-(theta - loc)^2 / (2 w^2))
    sigmoid : f = 1 / (1 + exp(-(theta - loc) / w))

Budget. For each design a run draws n0 outer pairs (theta_i, y_i) and an independent pool of n0
inner draws theta'_j, and evaluates the n0 x n0 likelihood matrix p(y_i | theta'_j).
All methods use exactly this matrix, so every method gets the same budget and the same samples.

Per-sample scores g_i (the integrand whose mean is the EIG):
    g_high_i = log p(y_i|theta_i) - log( mean_j p(y_i|theta'_j) )                  nested MC, tends to be too HIGH
    g_low_i  = log p(y_i|theta_i) - log( (p(y_i|theta_i) + sum_j p(y_i|theta'_j)) / (n0+1) )
                                                                                   contrastive, tends to be too LOW
Robust value (KL dual, on the empirical scores):
    I_eps = sup_{lambda>0} -lambda log mean_i exp(-g_i/lambda) - lambda eps
          = min over weights q with KL(q || uniform) <= eps of sum_i q_i g_i
solved by bisection on the tilt mu = 1/lambda (KL of the tilted weights is monotone in mu).

Methods
-------
eps0, fixed0.1, fixed1 : argmax over designs of I_eps computed from g_high with the given eps.
rule_B : eps_B = smallest eps on the grid whose average penalty  mean_xi (I_0 - I_eps)  is at
         least the average gap  mean_xi (mean g_high - mean g_low); then argmax_xi I_{eps_B}.
         Uses nothing beyond the one n0 x n0 matrix. No truth, no extra simulations.
rule_A : the outer samples are split into two halves (same inner pool). The first half proposes the
         design d(eps) = argmax_xi I_eps for every eps on the grid; the second half scores the proposed
         designs with eps = 0; the eps (hence design) with the best score wins.
The true EIG enters only through the regret  max_xi U(xi) - U(chosen).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

SIGMA = 0.15
LOG_NORM = -np.log(SIGMA * np.sqrt(2.0 * np.pi))
BUDGETS = (8, 16, 32, 64, 128)
EPS_GRID = np.concatenate([[0.0], np.logspace(-4, 0, 17)])   # 0, 1e-4, ..., 1 (four points per decade)
FIXED = {"fixed0.1": 0.1, "fixed1": 1.0}
SEED = 20261213


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


MODELS = {
    "bump": dict(locs=np.linspace(0.0, 2.5, 8), widths=np.array([0.3, 0.5, 0.8, 1.2, 2.0]),
                 f=lambda th, l, w: np.exp(-((th - l) ** 2) / (2.0 * w ** 2))),
    "sigmoid": dict(locs=np.linspace(-1.5, 1.5, 8), widths=np.array([0.1, 0.25, 0.5, 1.0, 2.0]),
                    f=lambda th, l, w: _sigmoid((th - l) / w)),
}


def designs(model):
    L, W = np.meshgrid(MODELS[model]["locs"], MODELS[model]["widths"], indexing="ij")
    return L.ravel(), W.ravel()


def true_eig(model):
    """True EIG of every design by 1-D quadrature over theta and y (used only to score regret)."""
    th = np.linspace(-7, 7, 6001)
    wth = np.exp(-th ** 2 / 2) / np.sqrt(2 * np.pi) * (th[1] - th[0])
    out = []
    for l, w in zip(*designs(model)):
        f = MODELS[model]["f"](th, l, w)
        ys = np.linspace(f.min() - 1.2, f.max() + 1.2, 1500)
        dy = ys[1] - ys[0]
        py = np.zeros_like(ys)
        for i in range(0, len(th), 500):
            d = (ys[:, None] - f[None, i:i + 500]) / SIGMA
            py += (np.exp(-0.5 * d ** 2) / (SIGMA * np.sqrt(2 * np.pi))) @ wth[i:i + 500]
        h_y = -(py * np.log(np.maximum(py, 1e-300))).sum() * dy
        out.append(h_y - 0.5 * np.log(2 * np.pi * np.e * SIGMA ** 2))   # H(y) - H(y|theta)
    return np.array(out)


def draw_scores(rng, model, R, n):
    """Returns g_high, g_low of shape (R, D, n): per-sample scores from one n x n evaluation matrix per design."""
    Ls, Ws = designs(model)
    f = MODELS[model]["f"]
    D = len(Ls)
    th = rng.standard_normal((R, D, n))      # outer prior draws
    z = rng.standard_normal((R, D, n))       # observation noise
    thp = rng.standard_normal((R, D, n))     # independent inner pool
    F = f(th, Ls[None, :, None], Ws[None, :, None])
    y = F + SIGMA * z
    Fp = f(thp, Ls[None, :, None], Ws[None, :, None])
    own = -0.5 * ((y - F) / SIGMA) ** 2 + LOG_NORM                              # log p(y_i | theta_i)
    ll = -0.5 * ((y[..., :, None] - Fp[..., None, :]) / SIGMA) ** 2 + LOG_NORM   # (R, D, n_out, n_in)
    lse = logsumexp(ll, axis=-1)
    g_high = own - (lse - np.log(n))
    g_low = own - (np.logaddexp(own, lse) - np.log(n + 1))
    return g_high, g_low


def robust_value(g, eps, iters=45):
    """inf over weights q, KL(q||uniform) <= eps, of E_q[g].  g: (..., n); eps: (K,) -> (..., K)."""
    eps = np.asarray(eps, float)
    n = g.shape[-1]
    gc = (g - g.mean(-1, keepdims=True))[..., None, :]            # (..., 1, n)
    shape = g.shape[:-1] + (len(eps),)
    lo = np.full(shape, -12.0)
    hi = np.full(shape, 12.0)                                      # bounds on log(mu), mu = 1/lambda

    def tilt(logmu):
        a = -np.exp(logmu)[..., None] * gc
        a -= a.max(-1, keepdims=True)
        w = np.exp(a)
        q = w / w.sum(-1, keepdims=True)
        kl = (q * (np.log(np.maximum(q, 1e-300)) + np.log(n))).sum(-1)
        return q, kl

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, kl = tilt(mid)
        too_big = kl > eps
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    q, _ = tilt(0.5 * (lo + hi))
    val = (q * g[..., None, :]).sum(-1)
    return np.where(eps == 0, g.mean(-1)[..., None], val)


def choose_rule_B(g_high, g_low, grid=EPS_GRID):
    V = robust_value(g_high, grid)                                # (R, D, K)
    I0 = V[..., 0]
    penalty = (I0[..., None] - V).mean(1)                         # (R, K): average over designs
    gap = (g_high.mean(-1) - g_low.mean(-1)).mean(1)              # (R,)
    ok = penalty >= gap[:, None] - 1e-12
    k = np.where(ok.any(1), ok.argmax(1), len(grid) - 1)
    return V[np.arange(len(k)), :, k].argmax(1), grid[k]


def choose_rule_A(g_high, grid=EPS_GRID):
    n = g_high.shape[-1]
    h = n // 2
    V = robust_value(g_high[..., :h], grid)                       # propose with first half of outer samples
    cand = V.argmax(1)                                            # (R, K) design proposed for each eps
    score = g_high[..., h:].mean(-1)                              # validate (eps = 0) on the other half
    s = np.take_along_axis(score, cand, 1)
    k = s.argmax(1)
    return cand[np.arange(len(k)), k], grid[k]


def run(reps, chunk_budget=2_000_000):
    rows, truth = [], {}
    for mi, model in enumerate(MODELS):
        truth[model] = true_eig(model)
        U = truth[model]
        for n in BUDGETS:
            rng = np.random.default_rng([SEED, mi, n])
            chunk = max(1, min(reps, chunk_budget // (40 * n * n)))
            done = 0
            t0 = time.time()
            while done < reps:
                R = min(chunk, reps - done)
                g_high, g_low = draw_scores(rng, model, R, n)
                picks = {}
                V = robust_value(g_high, [0.0] + list(FIXED.values()))
                picks["eps0"] = (V[..., 0].argmax(1), np.zeros(R))
                for j, (name, e) in enumerate(FIXED.items(), start=1):
                    picks[name] = (V[..., j].argmax(1), np.full(R, e))
                picks["rule_A"] = choose_rule_A(g_high)
                picks["rule_B"] = choose_rule_B(g_high, g_low)
                for name, (ch, eps) in picks.items():
                    for r in range(R):
                        rows.append((model, n, done + r, name, int(ch[r]), U.max() - U[ch[r]], float(eps[r])))
                done += R
            print(f"{model:8s} n0={n:4d}  {time.time() - t0:6.1f}s", flush=True)
    runs = pd.DataFrame(rows, columns=["model", "n0", "rep", "method", "design", "regret", "eps"])
    return runs, truth


def summarize(runs):
    regret = runs.pivot_table(index=["model", "method"], columns="n0", values="regret", aggfunc="mean")
    wide = runs.pivot_table(index=["model", "n0", "rep"], columns="method", values="regret")
    gains = []
    for m in wide.columns:
        if m == "eps0":
            continue
        d = (wide["eps0"] - wide[m]).groupby(["model", "n0"])
        gains.append(pd.DataFrame({"mean": d.mean(), "se": d.std() / np.sqrt(d.count()), "method": m}).reset_index())
    gain = pd.concat(gains)
    eps = (runs[runs.method.isin(["rule_A", "rule_B"])]
           .pivot_table(index=["model", "method"], columns="n0", values="eps", aggfunc="mean"))
    return regret, gain, eps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs, truth = run(30 if args.quick else 300)
    regret, gain, eps = summarize(runs)
    runs.to_csv(os.path.join(args.out, "rule_runs.csv"), index=False)
    regret.to_csv(os.path.join(args.out, "rule_regret.csv"))
    gain.to_csv(os.path.join(args.out, "rule_paired_gain.csv"), index=False)
    eps.to_csv(os.path.join(args.out, "rule_eps.csv"))
    for m, U in truth.items():
        Ls, Ws = designs(m)
        pd.DataFrame(dict(location=Ls, width=Ws, true_eig=U)).to_csv(os.path.join(args.out, f"true_eig_{m}.csv"), index=False)
    pd.set_option("display.width", 160)
    print("\nmean regret (nats)\n", regret.round(3))
    print("\nmean eps chosen\n", eps.round(4))
