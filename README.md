# Q01: calibrating the KL radius in robust expected information gain

Data Mining (16:960:588), Fall 2026, research question Q01. Darshesh Dave.

The write-up is the blog post in [`index.md`](index.md) (published with GitHub Pages, Cayman theme).

```bash
pip install numpy scipy pandas matplotlib
python reig_rule.py          # experiment -> data/*.csv   (~2 min; --quick for a smoke test)
python diagnostics.py        # gap/penalty diagnostics    (~2 min)
python make_figures.py       # figures -> assets/
```

* `reig_rule.py`: models, estimators, robust (KL-dual) value, Rule A, Rule B, baselines
* `diagnostics.py`, `make_figures.py`: Section 4.4 diagnostics and the figures
* `data/`: run-level and summary CSVs, true EIGs, and `reported_tables.csv` (the numbers printed in the post)
* `REPRODUCTION.md`: comparison of a fresh re-run with the printed tables
