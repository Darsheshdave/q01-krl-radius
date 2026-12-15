#!/usr/bin/env python3
"""
Diagnostics for the discrepancy rule (Rule B): how the sampling gap and the KL penalty behave.

Writes data/gap_diagnostics.csv (gap vs n0) and data/penalty_curves.csv (penalty vs eps).
Uses only the functions in reig_rule.py. Run:  python diagnostics.py
"""
import os
import numpy as np
import pandas as pd
from reig_rule import MODELS, BUDGETS, EPS_GRID, draw_scores, robust_value

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REPS = 300
dense = np.concatenate([[0.0], np.logspace(-5, 0, 31)])      # finer grid than Rule B, for the plot

gaps, curves = [], []
for mi, model in enumerate(MODELS):
    for n in BUDGETS:
        rng = np.random.default_rng([99, mi, n])
        gap_runs, pen_runs, var_runs = [], [], []
        for c in range(0, REPS, 10 if n <= 64 else 5):
            R = 10 if n <= 64 else 5
            gh, gl = draw_scores(rng, model, R, n)
            gap_runs.append((gh.mean(-1) - gl.mean(-1)).mean(1))            # average gap over designs, per run
            V = robust_value(gh, dense)
            pen_runs.append((V[..., :1] - V).mean(1))                       # average penalty over designs, (R, K)
            var_runs.append(gh.var(-1, ddof=1).mean(1))
        gap = np.concatenate(gap_runs)
        pen = np.concatenate(pen_runs).mean(0)
        gaps.append(dict(model=model, n0=n, mean_gap=gap.mean(), sd_gap=gap.std(), mean_var_g=np.concatenate(var_runs).mean()))
        for e, p in zip(dense, pen):
            curves.append(dict(model=model, n0=n, eps=e, mean_penalty=p, mean_gap=gap.mean()))
        print(f"{model:8s} n0={n:4d} mean gap={gap.mean():.4f} (sd {gap.std():.4f})", flush=True)

g = pd.DataFrame(gaps)
g.to_csv(os.path.join(OUT, "gap_diagnostics.csv"), index=False)
pd.DataFrame(curves).to_csv(os.path.join(OUT, "penalty_curves.csv"), index=False)
for m, d in g.groupby("model"):
    d = d.sort_values("n0")
    print(m, "gap ratio per doubling:", np.round(d.mean_gap.values[:-1] / d.mean_gap.values[1:], 2),
          "| implied eps ~ gap^2/(2 Var g):", np.round(d.mean_gap.values ** 2 / (2 * d.mean_var_g.values), 5))
