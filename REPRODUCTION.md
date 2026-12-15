# Reproduction check

`python reig_rule.py` (seed 20261213, 300 replications) was compared with the regret table printed in the post (`data/reported_tables.csv`).
`z` = (re-run − reported) / (√2 · standard error of the re-run mean), i.e. the difference in units of the combined Monte Carlo error, treating the reported number as an independent run of the same precision.

* 50 cells: mean |z| = 0.64, max |z| = 2.06, cells with |z| > 2: 1.
* Rule B average radius, re-run vs reported (bump): 0.0692 / 0.0172 / 0.0040 / 0.0010 / 0.0002 vs 0.0670 / 0.0165 / 0.0041 / 0.0009 / 0.0002; (sigmoid): 0.0590 / 0.0143 / 0.0030 / 0.0006 / 0.0002 vs 0.0587 / 0.0140 / 0.0029 / 0.0006 / 0.0002.
* Rule A average radius is **not** reproduced as closely: re-run ≈ 0.05–0.2 and declining slowly; the original figure reads ≈ 0.1–0.25. Regret of Rule A does agree. Tie-breaking among equal validation scores is one plausible cause; I did not investigate further.
* All qualitative conclusions of the post hold in the re-run (Rule B > ε = 0 for n0 ≤ 32 in both models; ε = 1 harmful for n0 ≥ 64; fixed ε = 0.1 better than Rule B for n0 ≤ 32; Rule A slightly worse than ε = 0 at n0 = 128).

| model | method | n0 | reported | re-run | s.e. | z |
|---|---|---|---|---|---|---|
| bump | eps0 | 8 | 0.280 | 0.316 | 0.012 | +2.06 |
| bump | eps0 | 16 | 0.298 | 0.287 | 0.013 | -0.62 |
| bump | eps0 | 32 | 0.155 | 0.153 | 0.011 | -0.12 |
| bump | eps0 | 64 | 0.050 | 0.054 | 0.006 | +0.49 |
| bump | eps0 | 128 | 0.022 | 0.023 | 0.002 | +0.27 |
| bump | fixed0.1 | 8 | 0.158 | 0.149 | 0.009 | -0.74 |
| bump | fixed0.1 | 16 | 0.067 | 0.068 | 0.005 | +0.17 |
| bump | fixed0.1 | 32 | 0.039 | 0.042 | 0.003 | +0.82 |
| bump | fixed0.1 | 64 | 0.037 | 0.035 | 0.002 | -0.79 |
| bump | fixed0.1 | 128 | 0.025 | 0.026 | 0.002 | +0.21 |
| bump | fixed1 | 8 | 0.079 | 0.082 | 0.005 | +0.43 |
| bump | fixed1 | 16 | 0.078 | 0.075 | 0.004 | -0.44 |
| bump | fixed1 | 32 | 0.066 | 0.075 | 0.005 | +1.32 |
| bump | fixed1 | 64 | 0.101 | 0.106 | 0.009 | +0.40 |
| bump | fixed1 | 128 | 0.201 | 0.199 | 0.015 | -0.09 |
| bump | rule_A | 8 | 0.160 | 0.159 | 0.009 | -0.07 |
| bump | rule_A | 16 | 0.128 | 0.141 | 0.010 | +0.93 |
| bump | rule_A | 32 | 0.083 | 0.098 | 0.009 | +1.24 |
| bump | rule_A | 64 | 0.056 | 0.049 | 0.004 | -1.14 |
| bump | rule_A | 128 | 0.031 | 0.034 | 0.002 | +0.93 |
| bump | rule_B | 8 | 0.187 | 0.179 | 0.010 | -0.60 |
| bump | rule_B | 16 | 0.156 | 0.165 | 0.011 | +0.57 |
| bump | rule_B | 32 | 0.087 | 0.093 | 0.008 | +0.54 |
| bump | rule_B | 64 | 0.041 | 0.042 | 0.004 | +0.13 |
| bump | rule_B | 128 | 0.022 | 0.023 | 0.002 | +0.28 |
| sigmoid | eps0 | 8 | 0.331 | 0.321 | 0.011 | -0.65 |
| sigmoid | eps0 | 16 | 0.297 | 0.311 | 0.011 | +0.88 |
| sigmoid | eps0 | 32 | 0.138 | 0.141 | 0.011 | +0.22 |
| sigmoid | eps0 | 64 | 0.041 | 0.049 | 0.005 | +1.11 |
| sigmoid | eps0 | 128 | 0.021 | 0.021 | 0.002 | +0.11 |
| sigmoid | fixed0.1 | 8 | 0.190 | 0.189 | 0.010 | -0.10 |
| sigmoid | fixed0.1 | 16 | 0.079 | 0.091 | 0.007 | +1.30 |
| sigmoid | fixed0.1 | 32 | 0.047 | 0.044 | 0.003 | -0.69 |
| sigmoid | fixed0.1 | 64 | 0.033 | 0.036 | 0.002 | +0.94 |
| sigmoid | fixed0.1 | 128 | 0.029 | 0.029 | 0.002 | -0.12 |
| sigmoid | fixed1 | 8 | 0.101 | 0.103 | 0.006 | +0.28 |
| sigmoid | fixed1 | 16 | 0.069 | 0.074 | 0.005 | +0.74 |
| sigmoid | fixed1 | 32 | 0.077 | 0.080 | 0.005 | +0.46 |
| sigmoid | fixed1 | 64 | 0.077 | 0.088 | 0.006 | +1.32 |
| sigmoid | fixed1 | 128 | 0.100 | 0.098 | 0.007 | -0.24 |
| sigmoid | rule_A | 8 | 0.177 | 0.186 | 0.009 | +0.71 |
| sigmoid | rule_A | 16 | 0.145 | 0.170 | 0.010 | +1.73 |
| sigmoid | rule_A | 32 | 0.082 | 0.080 | 0.007 | -0.19 |
| sigmoid | rule_A | 64 | 0.042 | 0.043 | 0.003 | +0.23 |
| sigmoid | rule_A | 128 | 0.033 | 0.032 | 0.002 | -0.41 |
| sigmoid | rule_B | 8 | 0.226 | 0.236 | 0.011 | +0.64 |
| sigmoid | rule_B | 16 | 0.190 | 0.219 | 0.011 | +1.82 |
| sigmoid | rule_B | 32 | 0.106 | 0.096 | 0.008 | -0.88 |
| sigmoid | rule_B | 64 | 0.037 | 0.041 | 0.004 | +0.69 |
| sigmoid | rule_B | 128 | 0.021 | 0.021 | 0.002 | -0.12 |
