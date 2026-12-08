"""TinyIDS experiment script (ICETICS-2027). Configure with env vars: TASK, TOP_K, DROP, SEEDS, OUT_DIR."""
import os, glob, time, json, random, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ---------------- configuration (environment variables) ----------------
E = os.environ.get
DATA_DIR       = E("DATA_DIR", "/kaggle/input/unb-cic-iot-dataset/wataiData/csv/CICIoT2023")
OUT_DIR        = E("OUT_DIR", "/content/results/main")
CACHE          = E("CACHE", "/content/ciciot_sample.parquet")
ROWS_PER_FILE  = int(E("ROWS_PER_FILE", "40000"))
MAX_FILES      = int(E("MAX_FILES", "25"))
TASK           = E("TASK", "8class")          # binary | 8class | 34class
TOP_K          = int(E("TOP_K", "20"))
DROP_FEATURES  = [f for f in E("DROP", "").split(",") if f]
SEEDS          = [int(x) for x in E("SEEDS", "42").split(",")]
CAP_PER_CLASS  = 60_000
FLOOR_PER_CLASS = int(E("FLOOR", "5000"))
EPOCHS         = int(E("EPOCHS", "30"))
BATCH          = 512
LAT_RUNS       = int(E("LAT_RUNS", "1000"))
SHAP_SAMPLES   = int(E("SHAP_SAMPLES", "300"))
for d in ("figures", "tables", "models"):
    os.makedirs(f"{OUT_DIR}/{d}", exist_ok=True)
print("CONFIG", dict(TASK=TASK, TOP_K=TOP_K, DROP=DROP_FEATURES, SEEDS=SEEDS, OUT_DIR=OUT_DIR), flush=True)

def set_seed(s):
    random.seed(s); np.random.seed(s)
    import tensorflow as tf; tf.random.set_seed(s)

# ---------------- labels: 34 -> 8 -> 2 (Neto et al., 2023) ----------------
LABELS_34 = {
    "DDoS": ["DDoS-ICMP_Flood", "DDoS-UDP_Flood", "DDoS-TCP_Flood", "DDoS-PSHACK_Flood",
             "DDoS-SYN_Flood", "DDoS-RSTFINFlood", "DDoS-SynonymousIP_Flood",
             "DDoS-ICMP_Fragmentation", "DDoS-UDP_Fragmentation", "DDoS-ACK_Fragmentation",
             "DDoS-HTTP_Flood", "DDoS-SlowLoris"],
    "DoS": ["DoS-UDP_Flood", "DoS-TCP_Flood", "DoS-SYN_Flood", "DoS-HTTP_Flood"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-udpplain", "Mirai-greip_flood"],
    "Recon": ["Recon-HostDiscovery", "Recon-OSScan", "Recon-PortScan", "Recon-PingSweep", "VulnerabilityScan"],
    "Spoofing": ["MITM-ArpSpoofing", "DNS_Spoofing"],
    "BruteForce": ["DictionaryBruteForce"],
    "Web": ["BrowserHijacking", "XSS", "Uploading_Attack", "SqlInjection", "CommandInjection", "Backdoor_Malware"],
    "Benign": ["BenignTraffic"],
}
TO_8 = {lab: cat for cat, labs in LABELS_34.items() for lab in labs}

def map_label(s, task):
    if task == "34class":
        return s
    cat = TO_8.get(s)
    if cat is None:
        u = s.lower()
        cat = ("Benign" if "benign" in u else "DDoS" if u.startswith("ddos") else
               "DoS" if u.startswith("dos") else "Mirai" if "mirai" in u else
               "Recon" if ("recon" in u or "vulnerab" in u) else
               "Spoofing" if "spoof" in u else "BruteForce" if "brute" in u else "Web")
    if task == "8class":
        return cat
    return "Benign" if cat == "Benign" else "Attack"

# ---------------- data ----------------
def load_ciciot(data_dir, rows_per_file, max_files, seed=42):
    if os.path.exists(CACHE):
        print("loading cached sample", CACHE, flush=True)
        return pd.read_parquet(CACHE)
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    assert files, f"No CSV files found in {data_dir}"
    pick = sorted(np.random.default_rng(seed).choice(len(files), min(max_files, len(files)), replace=False))
    parts = []
    for i, fi in enumerate(pick):
        d = pd.read_csv(files[fi])
        parts.append(d.sample(n=min(rows_per_file, len(d)), random_state=seed + i))
        print(f"[{i+1}/{len(pick)}] {os.path.basename(files[fi])}: {len(parts[-1]):,} rows", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(CACHE)
    return out

raw = load_ciciot(DATA_DIR, ROWS_PER_FILE, MAX_FILES)
raw = raw.rename(columns={"Label": "label"})

def clean(df):
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    feats = [c for c in df.columns if c != "label" and c not in DROP_FEATURES]
    const = [c for c in feats if df[c].nunique() <= 1]
    feats = [c for c in feats if c not in const]
    print(f"rows {n0:,} -> {len(df):,} | constant dropped: {const} | config dropped: {DROP_FEATURES}", flush=True)
    return df, feats

df, feat_cols = clean(raw)
df["y"] = df["label"].astype(str).map(lambda s: map_label(s, TASK))
classes = sorted(df["y"].unique())
cls2id = {c: i for i, c in enumerate(classes)}
print(TASK, "classes:", classes, flush=True)
dist = df["y"].value_counts().rename("count").to_frame()
dist["percent"] = (100 * dist["count"] / dist["count"].sum()).round(3)
dist.to_csv(f"{OUT_DIR}/tables/class_distribution_{TASK}.csv")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

def prepare(df, feat_cols, seed):
    X = df[feat_cols].values.astype(np.float32)
    y = df["y"].map(cls2id).values
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    sign_log = lambda a: np.sign(a) * np.log1p(np.abs(a))
    X_tr, X_va, X_te = sign_log(X_tr), sign_log(X_va), sign_log(X_te)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_va, X_te = (scaler.transform(a).astype(np.float32) for a in (X_tr, X_va, X_te))
    idx = np.random.default_rng(seed).choice(len(X_tr), size=min(50_000, len(X_tr)), replace=False)
    mi = mutual_info_classif(X_tr[idx], y_tr[idx], random_state=seed)
    order = np.argsort(mi)[::-1][:TOP_K]
    sel = [feat_cols[i] for i in order]
    X_tr, X_va, X_te = X_tr[:, order], X_va[:, order], X_te[:, order]
    counts = np.bincount(y_tr)
    X_tr, y_tr = RandomUnderSampler(sampling_strategy={c: min(n, CAP_PER_CLASS) for c, n in enumerate(counts)},
                                    random_state=seed).fit_resample(X_tr, y_tr)
    counts = np.bincount(y_tr)
    k = max(1, min(5, counts.min() - 1))
    X_tr, y_tr = SMOTE(sampling_strategy={c: max(n, FLOOR_PER_CLASS) for c, n in enumerate(counts)},
                       k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    mi_table = pd.DataFrame({"feature": feat_cols, "mutual_info": mi}).sort_values("mutual_info", ascending=False)
    return X_tr.astype(np.float32), y_tr, X_va, y_va, X_te, y_te, sel, mi_table

# ---------------- models ----------------
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def build_mlp(n_in, n_out):
    return tf.keras.Sequential([tf.keras.layers.Input((n_in,)),
        tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(n_out, activation="softmax")])

def build_cnn(n_in, n_out):
    return tf.keras.Sequential([tf.keras.layers.Input((n_in, 1)),
        tf.keras.layers.Conv1D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(n_out, activation="softmax")])

def train_keras(model, X_tr, y_tr, X_va, y_va, reshape):
    f = (lambda a: a[..., None]) if reshape else (lambda a: a)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
          tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)]
    h = model.fit(f(X_tr), y_tr, validation_data=(f(X_va), y_va), epochs=EPOCHS, batch_size=BATCH, callbacks=cb, verbose=0)
    return model, h.history

def to_tflite(model, X_rep, reshape, int8):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        rep = X_rep[np.random.default_rng(0).choice(len(X_rep), 500, replace=False)]
        if reshape: rep = rep[..., None]
        def gen():
            for r in rep:
                yield [r[None].astype(np.float32)]
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()

class TFLiteModel:
    def __init__(self, blob, reshape):
        self.blob, self.reshape = blob, reshape
        self.size_kb = len(blob) / 1024
        self.it = tf.lite.Interpreter(model_content=blob, num_threads=1)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
    def _q(self, x):
        if self.inp["dtype"] == np.int8:
            s, z = self.inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        return x.astype(self.inp["dtype"])
    def predict_one(self, x):
        x = x[None, :, None] if self.reshape else x[None]
        self.it.set_tensor(self.inp["index"], self._q(x)); self.it.invoke()
        return self.it.get_tensor(self.out["index"])
    def predict(self, X, bs=4096):
        it = tf.lite.Interpreter(model_content=self.blob, num_threads=os.cpu_count())
        preds = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            xb = xb[..., None] if self.reshape else xb
            it.resize_tensor_input(self.inp["index"], xb.shape); it.allocate_tensors()
            it.set_tensor(self.inp["index"], self._q(xb)); it.invoke()
            preds.append(np.argmax(it.get_tensor(self.out["index"]), axis=1))
        return np.concatenate(preds)

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix

def pin_one_core():
    try:
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]}); return True
    except Exception:
        return False
def unpin():
    try: os.sched_setaffinity(0, set(range(os.cpu_count())))
    except Exception: pass
def latency_ms(fn, X, runs=LAT_RUNS):
    for i in range(50): fn(X[i % len(X)])
    t = []
    for i in range(runs):
        x = X[i % len(X)]
        t0 = time.perf_counter(); fn(x); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))
def scores(y, p):
    return dict(accuracy=accuracy_score(y, p),
                precision_macro=precision_score(y, p, average="macro", zero_division=0),
                recall_macro=recall_score(y, p, average="macro", zero_division=0),
                f1_macro=f1_score(y, p, average="macro", zero_division=0),
                f1_weighted=f1_score(y, p, average="weighted", zero_division=0))

# ---------------- experiment ----------------
all_rows, per_class, artefacts = [], {}, {}
for seed in SEEDS:
    set_seed(seed)
    X_tr, y_tr, X_va, y_va, X_te, y_te, sel, mi_table = prepare(df, feat_cols, seed)
    print(f"seed {seed}: train {X_tr.shape}, val {X_va.shape}, test {X_te.shape}\nselected: {sel}", flush=True)
    n_cls = len(classes)
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed)
    t0 = time.time(); rf.fit(X_tr, y_tr); rf_t = time.time() - t0
    xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                        random_state=seed, objective="binary:logistic" if n_cls == 2 else "multi:softprob")
    t0 = time.time(); xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False); xgb_t = time.time() - t0
    print(f"  trees done RF {rf_t:.0f}s XGB {xgb_t:.0f}s", flush=True)
    t0 = time.time(); mlp, mlp_h = train_keras(build_mlp(TOP_K, n_cls), X_tr, y_tr, X_va, y_va, False); mlp_t = time.time() - t0
    t0 = time.time(); cnn, cnn_h = train_keras(build_cnn(TOP_K, n_cls), X_tr, y_tr, X_va, y_va, True); cnn_t = time.time() - t0
    print(f"  NNs done MLP {mlp_t:.0f}s CNN {cnn_t:.0f}s ({len(cnn_h['loss'])} epochs)", flush=True)
    lite = {"MLP-FP32": TFLiteModel(to_tflite(mlp, X_tr, False, False), False),
            "MLP-INT8": TFLiteModel(to_tflite(mlp, X_tr, False, True), False),
            "1D-CNN-FP32": TFLiteModel(to_tflite(cnn, X_tr, True, False), True),
            "1D-CNN-INT8": TFLiteModel(to_tflite(cnn, X_tr, True, True), True)}
    preds = {"Random Forest": rf.predict(X_te), "XGBoost": xgb.predict(X_te)}
    for k, m in lite.items():
        preds[k] = m.predict(X_te)
    np.savez_compressed(f"{OUT_DIR}/preds_seed{seed}.npz", y_te=y_te, **{k.replace(" ", "_"): v for k, v in preds.items()})
    rf.set_params(n_jobs=1); xgb.set_params(n_jobs=1)
    pinned = pin_one_core()
    lat = {"Random Forest": latency_ms(lambda x: rf.predict(x[None]), X_te),
           "XGBoost": latency_ms(lambda x: xgb.predict(x[None]), X_te)}
    for k, m in lite.items():
        lat[k] = latency_ms(m.predict_one, X_te)
    unpin()
    size = {"Random Forest": len(pickle.dumps(rf)) / 1024, "XGBoost": len(pickle.dumps(xgb)) / 1024}
    size.update({k: m.size_kb for k, m in lite.items()})
    params = {"Random Forest": None, "XGBoost": None, "MLP-FP32": mlp.count_params(), "MLP-INT8": mlp.count_params(),
              "1D-CNN-FP32": cnn.count_params(), "1D-CNN-INT8": cnn.count_params()}
    ttime = {"Random Forest": rf_t, "XGBoost": xgb_t, "MLP-FP32": mlp_t, "MLP-INT8": mlp_t, "1D-CNN-FP32": cnn_t, "1D-CNN-INT8": cnn_t}
    for name, p in preds.items():
        all_rows.append(dict(seed=seed, task=TASK, model=name, **scores(y_te, p), size_kb=size[name], params=params[name],
                             latency_median_ms=lat[name][0], latency_p95_ms=lat[name][1], train_time_s=ttime[name],
                             single_core_pinned=pinned, n_train=len(X_tr), n_test=len(X_te)))
        per_class.setdefault(name, []).append(classification_report(y_te, p, target_names=classes, output_dict=True, zero_division=0))
    artefacts[seed] = dict(xgb=xgb, lite=lite, preds=preds, X_te=X_te, y_te=y_te, X_tr=X_tr, sel=sel, mi=mi_table, hist=(mlp_h, cnn_h))
    print(pd.DataFrame([r for r in all_rows if r["seed"] == seed]).round(4).to_string(), flush=True)

# ---------------- tables ----------------
res = pd.DataFrame(all_rows)
res.to_csv(f"{OUT_DIR}/tables/raw_results_{TASK}.csv", index=False)
metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "size_kb", "latency_median_ms", "latency_p95_ms"]
order = ["Random Forest", "XGBoost", "MLP-FP32", "MLP-INT8", "1D-CNN-FP32", "1D-CNN-INT8"]
mean = res.groupby("model")[metrics].mean().loc[order]
std = res.groupby("model")[metrics].std().loc[order].fillna(0)
def fmt(m, s):
    return f"{100*m:.2f}" + (f" $\\pm$ {100*s:.2f}" if len(SEEDS) > 1 else "")
table = pd.DataFrame({
    "Acc. (\\%)": [fmt(mean.loc[m, "accuracy"], std.loc[m, "accuracy"]) for m in order],
    "Macro-P (\\%)": [fmt(mean.loc[m, "precision_macro"], std.loc[m, "precision_macro"]) for m in order],
    "Macro-R (\\%)": [fmt(mean.loc[m, "recall_macro"], std.loc[m, "recall_macro"]) for m in order],
    "Macro-F1 (\\%)": [fmt(mean.loc[m, "f1_macro"], std.loc[m, "f1_macro"]) for m in order],
    "Size (KB)": [f"{mean.loc[m, 'size_kb']:.1f}" for m in order],
    "Latency (ms)": [f"{mean.loc[m, 'latency_median_ms']:.3f}" for m in order]}, index=order)
table.to_csv(f"{OUT_DIR}/tables/main_results_{TASK}.csv")
open(f"{OUT_DIR}/tables/main_results_{TASK}.tex", "w").write(table.to_latex(escape=False, column_format="l" + "c" * table.shape[1]))
pc = pd.DataFrame({m: {c: np.mean([r[c]["f1-score"] for r in per_class[m]]) for c in classes} for m in order}).round(4)
pc.to_csv(f"{OUT_DIR}/tables/per_class_f1_{TASK}.csv")

# ---------------- figures ----------------
A = artefacts[SEEDS[0]]
cm = confusion_matrix(A["y_te"], A["preds"]["1D-CNN-INT8"], normalize="true")
small = len(classes) <= 8
fig, ax = plt.subplots(figsize=(3.6, 3.1) if small else (9, 8))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
if small:
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.colorbar(im, fraction=0.046); fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/confusion_1D-CNN-INT8_{TASK}.pdf", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.5))
for m in order:
    ax.scatter(mean.loc[m, "size_kb"], 100 * mean.loc[m, "f1_macro"], s=28)
    ax.annotate(m, (mean.loc[m, "size_kb"], 100 * mean.loc[m, "f1_macro"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Model size (KB, log scale)"); ax.set_ylabel("Macro-F1 (%)"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/figures/tradeoff_{TASK}.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- SHAP ----------------
import shap
rng = np.random.default_rng(0)
Xs = A["X_te"][rng.choice(len(A["X_te"]), SHAP_SAMPLES, replace=False)]
names = A["sel"]
sv = np.asarray(shap.TreeExplainer(A["xgb"]).shap_values(Xs))
imp_xgb = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
int8 = A["lite"]["1D-CNN-INT8"]
def f_int8(X):
    s, z = int8.out["quantization"]
    return np.vstack([(int8.predict_one(x.astype(np.float32)).astype(np.float32) - z) * s for x in X])
bg = shap.sample(A["X_tr"], 50, random_state=0)
sv_cnn = shap.Explainer(f_int8, shap.maskers.Independent(bg), algorithm="permutation")(Xs[:100], max_evals=2 * TOP_K + 1).values
imp_cnn = np.abs(sv_cnn).mean(axis=(0, 2)) if sv_cnn.ndim == 3 else np.abs(sv_cnn).mean(axis=0)
shap_tab = pd.DataFrame({"feature": names, "XGBoost_meanabsSHAP": imp_xgb, "CNN_INT8_meanabsSHAP": imp_cnn}).sort_values("CNN_INT8_meanabsSHAP", ascending=False)
shap_tab.to_csv(f"{OUT_DIR}/tables/shap_importance_{TASK}.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
t1 = shap_tab.head(10)[::-1]; axs[0].barh(t1["feature"], t1["CNN_INT8_meanabsSHAP"]); axs[0].set_title("TinyIDS 1D-CNN (INT8)", fontsize=8)
t2 = shap_tab.sort_values("XGBoost_meanabsSHAP", ascending=False).head(10)[::-1]
axs[1].barh(t2["feature"], t2["XGBoost_meanabsSHAP"], color="tab:orange"); axs[1].set_title("XGBoost (TreeSHAP)", fontsize=8)
for a in axs:
    a.tick_params(labelsize=6); a.set_xlabel("mean |SHAP|", fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/figures/shap_top10_{TASK}.pdf", bbox_inches="tight"); plt.close(fig)

for k, m in A["lite"].items():
    open(f"{OUT_DIR}/models/{k}_{TASK}.tflite", "wb").write(m.blob)
pd.DataFrame({"selected_feature": A["sel"]}).to_csv(f"{OUT_DIR}/tables/selected_features_{TASK}.csv", index=False)
A["mi"].to_csv(f"{OUT_DIR}/tables/mutual_information_{TASK}.csv", index=False)
json.dump(dict(task=TASK, seeds=SEEDS, rows_raw=int(len(raw)), rows_clean=int(len(df)), files=MAX_FILES, rows_per_file=ROWS_PER_FILE,
               top_k=TOP_K, dropped=DROP_FEATURES, classes=classes, tf=tf.__version__, cpu=os.cpu_count(),
               single_core_pinned=bool(res["single_core_pinned"].all())), open(f"{OUT_DIR}/run_summary_{TASK}.json", "w"), indent=2)
print(table.to_string()); print("DONE", OUT_DIR, flush=True)
