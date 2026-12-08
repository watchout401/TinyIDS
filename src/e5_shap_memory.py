"""E5: SHAP stability (FP32 vs INT8 vs XGBoost, same permutation-SHAP method) and deployment cost
(TensorFlow Lite Micro arena memory, model-only vs end-to-end latency on one core), 8-class without IAT.
Uses the INT8/FP32 MLP models saved by the E4 runs (one per seed) and rebuilds the identical split."""
import os, json, time, glob, warnings, resource
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
E = os.environ.get
R = E("R", "/content/drive/MyDrive/TinyIDS_revision")
SAMPLE = E("SAMPLE", "/content/ciciot_sample.parquet")
OUT = f"{R}/E5_shap_memory"; os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in E("SEEDS", "42,7,2027,11,123").split(",")]
DRAWS, NS, NBG, TOP_K = 3, int(E("NS", "200")), 50, 20
import tensorflow as tf, shap
from scipy.stats import spearmanr, kendalltau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

LABELS_34 = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "Recon", "Vuln": "Recon", "MITM": "Spoofing",
             "DNS_": "Spoofing", "Dicti": "BruteForce", "Benign": "Benign"}
def cat(l):
    for k, v in LABELS_34.items():
        if l.startswith(k): return v
    return "Web"
df = pd.read_parquet(SAMPLE).replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
feat_cols = [c for c in df.columns if c not in ("label", "IAT") and df[c].nunique() > 1]
classes = sorted(df["label"].map(cat).unique()); cid = {c: i for i, c in enumerate(classes)}; K = len(classes)
X = df[feat_cols].values.astype(np.float32); y = df["label"].map(cat).map(cid).values
slog = lambda a: np.sign(a) * np.log1p(np.abs(a))

def prepare(seed):  # identical to tinyids.py prepare(), but also returns the scaler and the feature order
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    sc = StandardScaler().fit(slog(X_tr))
    T = lambda A: sc.transform(slog(A)).astype(np.float32)
    raw_te = X_te.copy(); X_tr, X_te = T(X_tr), T(X_te)
    idx = np.random.default_rng(seed).choice(len(X_tr), size=min(50_000, len(X_tr)), replace=False)
    order = np.argsort(mutual_info_classif(X_tr[idx], y_tr[idx], random_state=seed))[::-1][:TOP_K]
    X_tr, X_te = X_tr[:, order], X_te[:, order]
    cnt = np.bincount(y_tr)
    X_tr, y_tr = RandomUnderSampler(sampling_strategy={c: min(n, 60_000) for c, n in enumerate(cnt)}, random_state=seed).fit_resample(X_tr, y_tr)
    cnt = np.bincount(y_tr); k = max(1, min(5, cnt.min() - 1))
    X_tr, y_tr = SMOTE(sampling_strategy={c: max(n, 5_000) for c, n in enumerate(cnt)}, k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    return X_tr.astype(np.float32), y_tr, X_te, y_te, raw_te, sc, order

def tflite_fn(path, threads=2):
    it = tf.lite.Interpreter(model_path=path, num_threads=threads); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    def f(A):
        A = np.asarray(A, np.float32); out = []
        for j in range(0, len(A), 16384):
            xb = A[j:j+16384]
            if i["dtype"] == np.int8:
                s, z = i["quantization"]; xb = np.clip(np.round(xb / s + z), -128, 127).astype(np.int8)
            it.resize_tensor_input(i["index"], xb.shape); it.allocate_tensors(); it.set_tensor(i["index"], xb); it.invoke()
            r = it.get_tensor(o["index"]).astype(np.float32)
            if o["dtype"] == np.int8:
                so, zo = o["quantization"]; r = (r - zo) * so
            out.append(r)
        return np.vstack(out)
    return f


import subprocess, sys
_CHILD = r'''
import numpy as np, sys
from tflite_micro.python.tflite_micro import runtime as tflm
blob = open(sys.argv[1], "rb").read(); n = int(sys.argv[2]); d = int(sys.argv[3])
it = tflm.Interpreter.from_bytes(blob, arena_size=n)
it.set_input(np.zeros((1, d), np.int8), 0); it.invoke(); it.get_output(0); print("OK")
'''
def _arena_ok(path, n, d):
    r = subprocess.run([sys.executable, "-c", _CHILD, path, str(n), str(d)], capture_output=True, text=True, timeout=120)
    return "OK" in r.stdout
def min_arena(path, d):
    """Smallest TensorFlow Lite Micro tensor arena (bytes) with which the model runs (binary search, 8-byte steps)."""
    lo, hi = 64, 1 << 20
    if not _arena_ok(path, hi, d): return None
    while hi - lo > 8:
        mid = (lo + hi) // 2
        if _arena_ok(path, mid, d): hi = mid
        else: lo = mid
    return hi

def importance(f, bg, Xs):
    v = shap.Explainer(f, shap.maskers.Independent(bg), algorithm="permutation")(Xs, max_evals=2 * TOP_K + 1).values
    return np.abs(v).mean(axis=(0, 2))

rows, imps = [], {}
for seed in SEEDS:
    mdir = f"{R}/E4/8class_s{seed}/models"
    if not os.path.exists(f"{mdir}/MLP-INT8_8class.tflite"):
        print("missing models for seed", seed, flush=True); continue
    if os.path.exists(f"{OUT}/seed{seed}.json"):
        continue
    t0 = time.time()
    X_tr, y_tr, X_te, y_te, raw_te, sc, order = prepare(seed)
    names = [feat_cols[j] for j in order]
    xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                        random_state=seed, objective="multi:softprob").fit(X_tr, y_tr)
    fns = {"FP32": tflite_fn(f"{mdir}/MLP-FP32_8class.tflite"), "INT8": tflite_fn(f"{mdir}/MLP-INT8_8class.tflite"),
           "XGBoost": xgb.predict_proba}
    bg = shap.sample(X_tr, NBG, random_state=seed)
    res = {"seed": seed, "features": names, "imp": {}}
    for d in range(DRAWS):
        Xs = X_te[np.random.default_rng(seed * 10 + d).choice(len(X_te), NS, replace=False)]
        for m, f in fns.items():
            res["imp"][f"{m}_d{d}"] = importance(f, bg, Xs).tolist()
    def cmp(a, b):
        a, b = np.array(a), np.array(b); ta, tb = set(np.argsort(a)[::-1][:10]), set(np.argsort(b)[::-1][:10])
        return dict(top10=len(ta & tb), top5=len(set(np.argsort(a)[::-1][:5]) & set(np.argsort(b)[::-1][:5])),
                    spearman=float(spearmanr(a, b).correlation), kendall=float(kendalltau(a, b).correlation))
    pairs = {}
    for d in range(DRAWS):
        for p, q in (("FP32", "INT8"), ("INT8", "XGBoost"), ("FP32", "XGBoost")):
            pairs.setdefault(f"{p}_vs_{q}", []).append(cmp(res["imp"][f"{p}_d{d}"], res["imp"][f"{q}_d{d}"]))
    for m in fns:
        pairs[f"{m}_across_draws"] = [cmp(res["imp"][f"{m}_d{a}"], res["imp"][f"{m}_d{b}"]) for a, b in ((0, 1), (0, 2), (1, 2))]
    res["pairs"] = {k: {mk: float(np.mean([v[mk] for v in vs])) for mk in vs[0]} for k, vs in pairs.items()}

    # ---- deployment cost (one core, one thread) ----
    blob = open(f"{mdir}/MLP-INT8_8class.tflite", "rb").read()
    try: os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
    except Exception: pass
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    it = tf.lite.Interpreter(model_content=blob, num_threads=1); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]; s, z = i["quantization"]
    mean, scale = sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)
    def model_only(xq):
        it.set_tensor(i["index"], xq); it.invoke(); return it.get_tensor(o["index"]).argmax()
    def end_to_end(xraw):
        x = (np.sign(xraw) * np.log1p(np.abs(xraw)) - mean) / scale
        xq = np.clip(np.round(x[order] / s + z), -128, 127).astype(np.int8)[None]
        return model_only(xq)
    xq_all = np.clip(np.round(X_te[:2000] / s + z), -128, 127).astype(np.int8)
    def lat(fn, A, n=2000):
        for j in range(100): fn(A[j % len(A)])
        t = []
        for j in range(n):
            t0_ = time.perf_counter(); fn(A[j % len(A)]); t.append((time.perf_counter() - t0_) * 1e3)
        return float(np.median(t)), float(np.percentile(t, 95))
    m_med, m_p95 = lat(lambda a: model_only(a[None]), xq_all)
    e_med, e_p95 = lat(end_to_end, raw_te[:2000])
    tb = time.perf_counter(); n_tp = 0
    while time.perf_counter() - tb < 3:
        end_to_end(raw_te[n_tp % 2000]); n_tp += 1
    res["deploy"] = dict(model_bytes=len(blob), model_only_ms=m_med, model_only_p95_ms=m_p95, e2e_ms=e_med, e2e_p95_ms=e_p95,
                         e2e_throughput_per_s=n_tp / 3.0, interpreter_maxrss_increase_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0,
                         preprocessing_ms=max(0.0, e_med - m_med))
    try:
        res["deploy"]["tflm_arena_bytes"] = min_arena(f"{mdir}/MLP-INT8_8class.tflite", TOP_K)
    except Exception as ex:
        res["deploy"]["tflm_error"] = repr(ex)[:300]
    try: os.sched_setaffinity(0, set(range(os.cpu_count())))
    except Exception: pass
    res["seconds"] = time.time() - t0
    json.dump(res, open(f"{OUT}/seed{seed}.json", "w"))
    print(f"seed {seed}: FP32-vs-INT8 {res['pairs']['FP32_vs_INT8']} | INT8-vs-XGB {res['pairs']['INT8_vs_XGBoost']} | deploy {res['deploy']}", flush=True)
print("E5_DONE", flush=True)
