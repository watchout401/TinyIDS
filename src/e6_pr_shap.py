"""E6: precision-recall analysis for the rare classes (Web, BruteForce) and aggregated SHAP importances.
8-class, IAT excluded, the same 70/15/15 split and preprocessing as tinyids.py / e5_shap_memory.py.
Uses the INT8/FP32 MLP models saved by the E4 runs; XGBoost and Random Forest are retrained per seed.
Outputs (in R/E6_pr_shap): pr_curves.csv (mean precision on a recall grid), ap_summary.csv (average precision,
5 seeds), shap_importance.csv (normalised mean |SHAP| per feature, aggregated over seeds and draws)."""
import os, json, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
E = os.environ.get
R = E("R", "/content/drive/MyDrive/TinyIDS_revision")
SAMPLE = E("SAMPLE", f"{R}/E3_generalization/sample_with_files.parquet")
OUT = f"{R}/E6_pr_shap"; os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in E("SEEDS", "42,7,2027,11,123").split(",")]
TOP_K = 20
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

LABELS_34 = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "Recon", "Vuln": "Recon", "MITM": "Spoofing",
             "DNS_": "Spoofing", "Dicti": "BruteForce", "Benign": "Benign"}
def cat(l):
    for k, v in LABELS_34.items():
        if l.startswith(k): return v
    return "Web"
df = pd.read_parquet(SAMPLE)
df = df.drop(columns=[c for c in ("file_idx",) if c in df.columns])
df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
feat_cols = [c for c in df.columns if c not in ("label", "IAT") and df[c].nunique() > 1]
classes = sorted(df["label"].map(cat).unique()); cid = {c: i for i, c in enumerate(classes)}; K = len(classes)
X = df[feat_cols].values.astype(np.float32); y = df["label"].map(cat).map(cid).values
print("rows", len(df), "features", len(feat_cols), "classes", classes, flush=True)
slog = lambda a: np.sign(a) * np.log1p(np.abs(a))

def prepare(seed):  # identical to e5_shap_memory.prepare()
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    sc = StandardScaler().fit(slog(X_tr))
    T = lambda A: sc.transform(slog(A)).astype(np.float32)
    X_tr, X_te = T(X_tr), T(X_te)
    idx = np.random.default_rng(seed).choice(len(X_tr), size=min(50_000, len(X_tr)), replace=False)
    order = np.argsort(mutual_info_classif(X_tr[idx], y_tr[idx], random_state=seed))[::-1][:TOP_K]
    X_tr, X_te = X_tr[:, order], X_te[:, order]
    cnt = np.bincount(y_tr)
    X_tr, y_tr = RandomUnderSampler(sampling_strategy={c: min(n, 60_000) for c, n in enumerate(cnt)}, random_state=seed).fit_resample(X_tr, y_tr)
    cnt = np.bincount(y_tr); k = max(1, min(5, cnt.min() - 1))
    X_tr, y_tr = SMOTE(sampling_strategy={c: max(n, 5_000) for c, n in enumerate(cnt)}, k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    return X_tr.astype(np.float32), y_tr, X_te, y_te

def tflite_proba(path, A):
    it = tf.lite.Interpreter(model_path=path, num_threads=os.cpu_count())
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    xb = np.asarray(A, np.float32)
    if i["dtype"] == np.int8:
        s, z = i["quantization"]; xb = np.clip(np.round(xb / s + z), -128, 127).astype(np.int8)
    it.resize_tensor_input(i["index"], xb.shape); it.allocate_tensors(); it.set_tensor(i["index"], xb); it.invoke()
    r = it.get_tensor(o["index"]).astype(np.float32)
    if o["dtype"] == np.int8:
        so, zo = o["quantization"]; r = (r - zo) * so
    return r

GRID = np.linspace(0, 1, 101)
rows_ap, curves = [], {}
for seed in SEEDS:
    f = f"{OUT}/seed{seed}.json"
    if os.path.exists(f):
        res = json.load(open(f))
    else:
        mdir = f"{R}/E4/8class_s{seed}/models"
        X_tr, y_tr, X_te, y_te = prepare(seed)
        P = {"MLP-INT8": tflite_proba(f"{mdir}/MLP-INT8_8class.tflite", X_te),
             "MLP-FP32": tflite_proba(f"{mdir}/MLP-FP32_8class.tflite", X_te),
             "XGBoost": XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                                      random_state=seed, objective="multi:softprob").fit(X_tr, y_tr).predict_proba(X_te),
             "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed).fit(X_tr, y_tr).predict_proba(X_te)}
        res = {"seed": seed, "n_test": int(len(y_te)), "pos": {}, "ap": {}, "curve": {}, "macro_f1_check": {}}
        from sklearn.metrics import f1_score
        for m, p in P.items():
            res["macro_f1_check"][m] = float(f1_score(y_te, p.argmax(1), average="macro"))
            for c in classes:
                yb = (y_te == cid[c]).astype(int); s = p[:, cid[c]]
                res["pos"][c] = int(yb.sum())
                res["ap"][f"{m}|{c}"] = float(average_precision_score(yb, s))
                if c in ("Web", "BruteForce"):
                    pr, rc, _ = precision_recall_curve(yb, s)
                    # interpolated precision (max precision at recall >= r), standard for averaging PR curves
                    ip = [float(pr[rc >= r].max()) if (rc >= r).any() else 0.0 for r in GRID]
                    res["curve"][f"{m}|{c}"] = ip
        json.dump(res, open(f, "w"))
    print(f"seed {seed}: pos {res['pos']} | macroF1 {res['macro_f1_check']}", flush=True)
    for k, v in res["ap"].items():
        m, c = k.split("|"); rows_ap.append(dict(seed=seed, model=m, cls=c, ap=v, prevalence=res["pos"][c] / res["n_test"]))
    for k, v in res["curve"].items():
        curves.setdefault(k, []).append(v)

ap = pd.DataFrame(rows_ap)
ap.groupby(["model", "cls"]).agg(ap_mean=("ap", "mean"), ap_std=("ap", "std"), prevalence=("prevalence", "mean")).reset_index().to_csv(f"{OUT}/ap_summary.csv", index=False)
cv = pd.DataFrame({"recall": GRID})
for k, v in curves.items():
    a = np.array(v); cv[k + "|mean"] = a.mean(0); cv[k + "|std"] = a.std(0, ddof=1)
cv.to_csv(f"{OUT}/pr_curves.csv", index=False)

# ---- aggregated SHAP importances from E5 (normalised per seed and draw so every run sums to 1) ----
rows = []
for fjs in sorted(glob.glob(f"{R}/E5_shap_memory/seed*.json")):
    r = json.load(open(fjs))
    for k, v in r["imp"].items():
        m, d = k.rsplit("_d", 1); v = np.array(v); v = v / v.sum()
        for name, val in zip(r["features"], v):
            rows.append(dict(seed=r["seed"], model=m, draw=int(d), feature=name, imp=float(val)))
sh = pd.DataFrame(rows)
n_runs = sh.groupby("model")[["seed", "draw"]].apply(lambda d: len(d.drop_duplicates())).to_dict()
agg = sh.groupby(["model", "feature"]).imp.sum().reset_index()
agg["imp"] = agg.apply(lambda r: r.imp / n_runs[r.model], axis=1)  # features missing in a seed count as 0
sel = sh.groupby(["model", "feature"]).seed.nunique().reset_index(name="n_seeds")
agg.merge(sel, on=["model", "feature"]).to_csv(f"{OUT}/shap_importance.csv", index=False)
print(pd.read_csv(f"{OUT}/ap_summary.csv").to_string(), flush=True)
print("E6_DONE", flush=True)
