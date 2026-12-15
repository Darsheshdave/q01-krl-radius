#!/usr/bin/env python3
"""
Builds the figures in assets/ for the blog.

* heatmaps : true EIG of the 40 designs (data/true_eig_*.csv, from reig_rule.py)
* regret / gain / eps figures : plotted from data/reported_tables.csv, i.e. exactly the numbers printed
  in the post's tables (a seed-dependent re-run of reig_rule.py agrees with them within Monte Carlo
  error; see REPRODUCTION.md)
* penalty figure : data/penalty_curves.csv and data/gap_diagnostics.csv (diagnostics.py)

Run:  python make_figures.py   (needs numpy, pandas, matplotlib)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
D, A = os.path.join(HERE, "data"), os.path.join(HERE, "assets")
os.makedirs(A, exist_ok=True)

INK, BG = "#1f2d33", "#ffffff"
C = {"eps0": "#1fa3b8", "fixed0.1": "#e8913a", "fixed1": "#b23a36", "rule_A": "#9a9a6e", "rule_B": "#2b4c5a"}
LAB = {"eps0": "ε = 0", "fixed0.1": "fixed ε = 0.1", "fixed1": "fixed ε = 1", "rule_A": "Rule A (validated)", "rule_B": "Rule B (discrepancy)"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "legend.frameon": False})
NS = [8, 16, 32, 64, 128]
TITLE = {"bump": "Bump sensor", "sigmoid": "Sigmoid dose-response"}

# ---- reported tables (copied from the post) -------------------------------------------------------------
reg = pd.read_csv(os.path.join(D, "reported_tables.csv"))


def series(table, model, method):
    r = reg[(reg.table == table) & (reg.model == model) & (reg.method == method)].iloc[0]
    return np.array([r[f"n{n}"] for n in NS]), np.array([r[f"se{n}"] for n in NS])


# ---- Fig 1: true EIG heatmaps ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 4.1))
for ax, m in zip(axs, ["bump", "sigmoid"]):
    t = pd.read_csv(os.path.join(D, f"true_eig_{m}.csv"))
    locs, widths = np.sort(t.location.unique()), np.sort(t.width.unique())
    Z = t.pivot(index="location", columns="width", values="true_eig").loc[locs, widths].values
    im = ax.imshow(Z, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{w:g}" for w in widths])
    ax.set_yticks(range(8)); ax.set_yticklabels([f"{l:.2f}" for l in locs])
    ax.set_xlabel("width"); ax.set_ylabel("location"); ax.set_title(TITLE[m])
    b = np.unravel_index(Z.argmax(), Z.shape); ax.plot(b[1], b[0], "w*", ms=13, mec=INK)
    cb = fig.colorbar(im, ax=ax); cb.set_label("true EIG (nats)")
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(A, "fig1_true_eig.png"), dpi=170); plt.close(fig)

# ---- Fig 2: regret vs budget ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, m in zip(axs, ["bump", "sigmoid"]):
    for meth in ["eps0", "fixed0.1", "fixed1", "rule_A", "rule_B"]:
        y, _ = series("regret", m, meth)
        ax.plot(NS, y, "-o", color=C[meth], lw=3.2 if meth == "rule_B" else 1.7, ms=6, label=LAB[meth],
                zorder=3 if meth == "rule_B" else 2)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.3]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.3"])
    ax.minorticks_off(); ax.grid(alpha=.25); ax.set_title(TITLE[m]); ax.set_xlabel("samples per design, n0")
axs[0].set_ylabel("mean regret (nats)")
axs[0].legend(loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(A, "fig2_regret.png"), dpi=170); plt.close(fig)

# ---- Fig 3: paired gain over eps = 0 with standard errors ---------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, m in zip(axs, ["bump", "sigmoid"]):
    ax.axhline(0, color="#555", lw=1)
    for k, meth in enumerate(["fixed0.1", "fixed1", "rule_A", "rule_B"]):
        y, se = series("gain", m, meth)
        x = np.arange(5) + (k - 1.5) * 0.14
        ax.errorbar(x, y, yerr=se, fmt="o-" if meth == "rule_B" else "o--", color=C[meth], lw=2.6 if meth == "rule_B" else 1.4,
                    ms=5, capsize=2.5, label=LAB[meth])
    ax.set_xticks(range(5)); ax.set_xticklabels([str(n) for n in NS]); ax.grid(alpha=.25)
    ax.set_title(TITLE[m]); ax.set_xlabel("samples per design, n0")
axs[0].set_ylabel("gain over ε = 0 (nats; mean ± s.e.)")
axs[0].legend(fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(A, "fig3_gain.png"), dpi=170); plt.close(fig)

# ---- Fig 4: chosen eps vs budget -------------------------------------------------------------------------
rerun = pd.read_csv(os.path.join(D, "rule_eps.csv")).set_index(["model", "method"])
fig, ax = plt.subplots(figsize=(5.8, 4.3))
for m, mk in [("bump", "o"), ("sigmoid", "s")]:
    y, _ = series("eps", m, "rule_B")
    ax.plot(NS, y, "-", marker=mk, color=C["rule_B"], lw=2.4, label=f"Rule B, {m}" + ("" if m == "bump" else " "))
    ya = rerun.loc[(m, "rule_A")].values.astype(float)
    ax.plot(NS, ya, "--", marker=mk, color=C["rule_A"], lw=1.6, label=f"Rule A, {m} (re-run)")
n = np.array(NS, float); ref = 0.067 * (8 / n) ** 2
ax.plot(NS, ref, ":", color="#444", lw=1.2, label="slope −2 (÷4 per doubling)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(k) for k in NS]); ax.minorticks_off()
ax.set_xlabel("samples per design, n0"); ax.set_ylabel("average chosen ε"); ax.grid(alpha=.25); ax.legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(A, "fig4_eps.png"), dpi=170); plt.close(fig)

# ---- Fig 5: why Rule B works: penalty curve crosses the sampling gap ------------------------------------------
pc = pd.read_csv(os.path.join(D, "penalty_curves.csv"))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
cmap = plt.get_cmap("viridis")
for ax, m in zip(axs, ["bump", "sigmoid"]):
    for i, n in enumerate(NS):
        d = pc[(pc.model == m) & (pc.n0 == n) & (pc.eps > 0)]
        col = cmap(i / 4.2)
        ax.plot(d.eps, d.mean_penalty, "-", color=col, lw=2, label=f"n0 = {n}")
        ax.axhline(d.mean_gap.iloc[0], color=col, lw=1, ls=":")
        # crossing
        e, p, g = d.eps.values, d.mean_penalty.values, d.mean_gap.iloc[0]
        if (p >= g).any():
            j = np.argmax(p >= g)
            if j > 0:
                x = np.exp(np.interp(np.log(g), np.log(p[j - 1:j + 1]), np.log(e[j - 1:j + 1])))
                ax.plot([x], [g], "o", color=col, ms=6, mec=INK, zorder=4)
    e = np.logspace(-5, 0, 50); ax.plot(e, 0.45 * np.sqrt(e), "k--", lw=1, alpha=.6, label="∝ √ε")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("KL radius ε"); ax.set_title(TITLE[m]); ax.grid(alpha=.25)
    ax.set_ylim(3e-3, 1.0)
axs[0].set_ylabel("average penalty  mean_ξ (I₀ − I_ε)   [nats]")
axs[0].legend(fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(A, "fig5_penalty_vs_gap.png"), dpi=170); plt.close(fig)
print("figures written to", A)
