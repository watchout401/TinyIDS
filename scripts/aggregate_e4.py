"""Aggregate the 5-seed E4 runs of tinyids.py into the summary tables used in the paper.

Expects one tinyids.py output folder per task and seed: <ROOT>/<task>_s<seed>/ containing
tables/raw_results_<task>.csv and preds_seed<seed>.npz (written by tinyids.py).

Writes <ROOT>/summary_E4_<task>.csv  (mean +- sample std over seeds, 95% t-interval for macro-F1)
   and <ROOT>/summary_significance.csv (paired t-test on per-seed macro-F1, two-sided, df = n_seeds-1;
        McNemar test with continuity correction on each seed's shared test set; min/max p over seeds).

Usage: python aggregate_e4.py /content/drive/MyDrive/TinyIDS_revision/E4 42,7,2027,11,123
"""
import sys, os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/TinyIDS_revision/E4"
SEEDS = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "42,7,2027,11,123").split(",")]
TASKS = ("binary", "8class", "34class")
PAIRS = [("MLP-INT8", "XGBoost"), ("MLP-INT8", "MLP-FP32"), ("1D-CNN-INT8", "1D-CNN-FP32"), ("MLP-INT8", "Random Forest")]

def ms(x):
    x = 100 * np.asarray(x, float)
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"

def ci95(x):
    x = 100 * np.asarray(x, float); n = len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return f"[{x.mean() - h:.2f}, {x.mean() + h:.2f}]"

def mcnemar_p(y, a, b):
    """McNemar test with continuity correction on the discordant pairs of two classifiers."""
    ra, rb = (a == y), (b == y)
    n01, n10 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    if n01 + n10 == 0:
        return 1.0
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return float(stats.chi2.sf(chi2, 1))

sig_rows = []
for task in TASKS:
    raws = []
    for s in SEEDS:
        f = f"{ROOT}/{task}_s{s}/tables/raw_results_{task}.csv"
        if os.path.exists(f):
            raws.append(pd.read_csv(f))
    if not raws:
        print("no runs for", task); continue
    raw = pd.concat(raws)
    rows = []
    for m, g in raw.groupby("model"):
        rows.append(dict(model=m, n_seeds=len(g), accuracy=ms(g.accuracy), macro_f1=ms(g.f1_macro),
                         macro_P=ms(g.precision_macro), macro_R=ms(g.recall_macro), f1_ci95=ci95(g.f1_macro),
                         size_kb=round(g.size_kb.mean(), 1), lat_ms=round(g.latency_median_ms.mean(), 4)))
    pd.DataFrame(rows).to_csv(f"{ROOT}/summary_E4_{task}.csv", index=False)
    for a, b in PAIRS:
        fa = raw[raw.model == a].sort_values("seed").f1_macro.values
        fb = raw[raw.model == b].sort_values("seed").f1_macro.values
        if len(fa) != len(fb) or len(fa) < 2:
            continue
        p_t = float(stats.ttest_rel(fa, fb).pvalue)
        pm = []
        for s in SEEDS:
            f = f"{ROOT}/{task}_s{s}/preds_seed{s}.npz"
            if os.path.exists(f):
                d = np.load(f)
                pm.append(mcnemar_p(d["y_te"], d[a.replace(" ", "_")], d[b.replace(" ", "_")]))
        sig_rows.append(dict(task=task, a=a, b=b, mean_diff_f1=round(100 * (fa.mean() - fb.mean()), 2),
                             paired_t_p=round(p_t, 4), mcnemar_p_max=max(pm) if pm else np.nan,
                             mcnemar_p_min=min(pm) if pm else np.nan))
pd.DataFrame(sig_rows).to_csv(f"{ROOT}/summary_significance.csv", index=False)
print(pd.DataFrame(sig_rows).to_string())
