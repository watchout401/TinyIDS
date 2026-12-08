"""E1 + E2: rare-attack experiments for the TinyIDS revision (8-class, without IAT).

E1  Rare-class enrichment: every Web and Brute Force row from the CSV files that are NOT in the
    1M-flow sample. Those files are split in two by file: even-indexed files enrich training,
    odd-indexed files form a large held-out "rare holdout" used only to measure recall.
E2  Training strategies for the unchanged MLP (3,688 params): cross-entropy, class-weighted
    cross-entropy, focal loss (gamma=2), and cost-sensitive decision offsets tuned on validation
    (folded into the output bias, so the INT8 model size does not change). XGBoost is the reference.
Precision/F1 are measured on the natural-distribution test split of the 1M sample; recall on the
rare holdout. Results are written per (seed, variant) so a disconnect loses at most one run.
"""
import os, glob, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
E = os.environ.get
DATA_DIR = E("DATA_DIR", "/kaggle/input/unb-cic-iot-dataset/wataiData/csv/CICIoT2023")
SAMPLE = E("SAMPLE", "/content/ciciot_sample.parquet")
OUT = E("OUT", "/content/drive/MyDrive/TinyIDS_revision/E2_rare")
SEEDS = [int(s) for s in E("SEEDS", "42,7,2027,11,123").split(",")]
EPOCHS = int(E("EPOCHS", "30")); TOP_K = 20; CAP, FLOOR = 60_000, 5_000
N_SAMPLED_FILES = int(E("MAX_FILES", "25"))
os.makedirs(f"{OUT}/runs", exist_ok=True)

LABELS_34 = {
    "DDoS": ["DDoS-ICMP_Flood", "DDoS-UDP_Flood", "DDoS-TCP_Flood", "DDoS-PSHACK_Flood", "DDoS-SYN_Flood",
             "DDoS-RSTFINFlood", "DDoS-SynonymousIP_Flood", "DDoS-ICMP_Fragmentation", "DDoS-UDP_Fragmentation",
             "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-SlowLoris"],
    "DoS": ["DoS-UDP_Flood", "DoS-TCP_Flood", "DoS-SYN_Flood", "DoS-HTTP_Flood"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-udpplain", "Mirai-greip_flood"],
    "Recon": ["Recon-HostDiscovery", "Recon-OSScan", "Recon-PortScan", "Recon-PingSweep", "VulnerabilityScan"],
    "Spoofing": ["MITM-ArpSpoofing", "DNS_Spoofing"],
    "BruteForce": ["DictionaryBruteForce"],
    "Web": ["BrowserHijacking", "XSS", "Uploading_Attack", "SqlInjection", "CommandInjection", "Backdoor_Malware"],
    "Benign": ["BenignTraffic"]}
TO_8 = {l: c for c, ls in LABELS_34.items() for l in ls}
RARE_LABELS = LABELS_34["Web"] + LABELS_34["BruteForce"]

# ---------------- E1: rare rows from the files outside the sample ----------------
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
sampled = set(np.random.default_rng(42).choice(len(files), min(N_SAMPLED_FILES, len(files)), replace=False).tolist())
others = [i for i in range(len(files)) if i not in sampled]
rare_cache = f"{OUT}/rare_rows.parquet"
if os.path.exists(rare_cache):
    rare = pd.read_parquet(rare_cache)
else:
    parts = []
    for n, i in enumerate(others):
        d = pd.read_csv(files[i], engine="pyarrow")
        d = d[d["label"].isin(RARE_LABELS)].copy(); d["file_idx"] = i
        parts.append(d)
        if n % 20 == 0:
            print(f"scanned {n+1}/{len(others)} files, rare rows so far {sum(len(p) for p in parts):,}", flush=True)
    rare = pd.concat(parts, ignore_index=True); rare.to_parquet(rare_cache)
rare["role"] = np.where(rare["file_idx"].map(lambda i: others.index(i) % 2 == 0), "enrich", "holdout")
print("rare rows by role and class:\n", rare.groupby(["role", rare["label"].map(TO_8)]).size(), flush=True)

base = pd.read_parquet(SAMPLE).replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
feat_all = [c for c in base.columns if c not in ("label", "IAT")]
const = [c for c in feat_all if base[c].nunique() <= 1]
feats = [c for c in feat_all if c not in const]
classes = sorted(set(TO_8.values())); cid = {c: i for i, c in enumerate(classes)}; K = len(classes)
rare = rare.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
yb = base["label"].map(TO_8).map(cid).values; Xb = base[feats].values.astype(np.float32)
Xr_en = rare.loc[rare.role == "enrich", feats].values.astype(np.float32)
yr_en = rare.loc[rare.role == "enrich", "label"].map(TO_8).map(cid).values
Xr_ho = rare.loc[rare.role == "holdout", feats].values.astype(np.float32)
yr_ho = rare.loc[rare.role == "holdout", "label"].map(TO_8).map(cid).values
json.dump({"classes": classes, "features_before_selection": feats, "dropped_constant": const,
           "n_base": int(len(base)), "n_enrich": int(len(yr_en)), "n_holdout": int(len(yr_ho)),
           "enrich_per_class": {classes[c]: int((yr_en == c).sum()) for c in np.unique(yr_en)},
           "holdout_per_class": {classes[c]: int((yr_ho == c).sum()) for c in np.unique(yr_ho)}},
          open(f"{OUT}/data_summary.json", "w"), indent=2)

# ---------------- E2 ----------------
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, confusion_matrix
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

slog = lambda a: np.sign(a) * np.log1p(np.abs(a))

def balance(X, y, seed):
    cnt = np.bincount(y, minlength=K)
    X, y = RandomUnderSampler(sampling_strategy={c: min(n, CAP) for c, n in enumerate(cnt) if n}, random_state=seed).fit_resample(X, y)
    cnt = np.bincount(y, minlength=K)
    k = max(1, min(5, cnt[cnt > 0].min() - 1))
    X, y = SMOTE(sampling_strategy={c: max(n, FLOOR) for c, n in enumerate(cnt) if n}, k_neighbors=k, random_state=seed).fit_resample(X, y)
    return X.astype(np.float32), y

def build_mlp():
    return tf.keras.Sequential([tf.keras.layers.Input((TOP_K,)), tf.keras.layers.Dense(64, activation="relu"),
                                tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(32, activation="relu"),
                                tf.keras.layers.Dense(K, activation="softmax")])

def focal(gamma=2.0):
    def loss(y_true, y_pred):
        yt = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        pt = tf.gather(tf.clip_by_value(y_pred, 1e-7, 1.0), yt, axis=1, batch_dims=1)
        return tf.reduce_mean(-tf.pow(1.0 - pt, gamma) * tf.math.log(pt))
    return loss

def train(Xtr, ytr, Xva, yva, loss="ce", cw=None, seed=0):
    tf.keras.utils.set_random_seed(seed)
    m = build_mlp()
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=focal() if loss == "focal" else "sparse_categorical_crossentropy")
    cb = [tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)]
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=512, class_weight=cw, callbacks=cb, verbose=0)
    return m

def int8_probs(model, Xrep, X):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    rep = Xrep[np.random.default_rng(0).choice(len(Xrep), 500, replace=False)]
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    blob = conv.convert()
    it = tf.lite.Interpreter(model_content=blob, num_threads=os.cpu_count())
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    (s, z), (so, zo) = i["quantization"], o["quantization"]
    def run(A):
        out = []
        for j in range(0, len(A), 8192):
            xb = np.clip(np.round(A[j:j+8192] / s + z), -128, 127).astype(np.int8)
            it.resize_tensor_input(i["index"], xb.shape); it.allocate_tensors()
            it.set_tensor(i["index"], xb); it.invoke()
            out.append((it.get_tensor(o["index"]).astype(np.float32) - zo) * so)
        return np.vstack(out)
    return run, len(blob)

def tune_offsets(P, y):
    L = np.log(np.clip(P, 1e-4, 1)); b = np.zeros(K); best = f1_score(y, L.argmax(1), average="macro")
    for _ in range(2):
        for c in range(K):
            for g in np.arange(-4, 4.01, 0.25):
                bb = b.copy(); bb[c] = g
                sc = f1_score(y, (L + bb).argmax(1), average="macro")
                if sc > best + 1e-6:
                    best, b = sc, bb
    return b

def evaluate(pred_te, y_te, pred_ho, y_ho):
    p, r, f, s = precision_recall_fscore_support(y_te, pred_te, labels=range(K), zero_division=0)
    res = {"accuracy": accuracy_score(y_te, pred_te), "macro_f1": f1_score(y_te, pred_te, average="macro"),
           "macro_recall": float(np.mean(r)), "macro_precision": float(np.mean(p))}
    for c, name in enumerate(classes):
        res[f"P_{name}"], res[f"R_{name}"], res[f"F1_{name}"], res[f"n_{name}"] = float(p[c]), float(r[c]), float(f[c]), int(s[c])
    for name in ("Web", "BruteForce"):
        m = y_ho == cid[name]
        res[f"holdoutR_{name}"] = float((pred_ho[m] == cid[name]).mean()) if m.any() else None
        res[f"holdoutN_{name}"] = int(m.sum())
        res[f"holdout_to_benign_{name}"] = float((pred_ho[m] == cid["Benign"]).mean()) if m.any() else None
    return res

for seed in SEEDS:
    tr_i, tmp_i = train_test_split(np.arange(len(yb)), test_size=0.30, stratify=yb, random_state=seed)
    va_i, te_i = train_test_split(tmp_i, test_size=0.50, stratify=yb[tmp_i], random_state=seed)
    scaler = StandardScaler().fit(slog(Xb[tr_i]))
    T = lambda A: scaler.transform(slog(A)).astype(np.float32)
    Xtr, Xva, Xte, Xen, Xho = T(Xb[tr_i]), T(Xb[va_i]), T(Xb[te_i]), T(Xr_en), T(Xr_ho)
    ytr, yva, yte = yb[tr_i], yb[va_i], yb[te_i]
    idx = np.random.default_rng(seed).choice(len(Xtr), min(50_000, len(Xtr)), replace=False)
    order = np.argsort(mutual_info_classif(Xtr[idx], ytr[idx], random_state=seed))[::-1][:TOP_K]
    Xtr, Xva, Xte, Xen, Xho = (A[:, order] for A in (Xtr, Xva, Xte, Xen, Xho))
    data = {"base": balance(Xtr, ytr, seed), "enriched": balance(np.vstack([Xtr, Xen]), np.concatenate([ytr, yr_en]), seed)}
    for dname, (XT, yT) in data.items():
        cnt = np.bincount(yT, minlength=K); cw = {c: float(len(yT) / (K * n)) for c, n in enumerate(cnt) if n}
        jobs = [("XGBoost", None), ("MLP-CE", "ce"), ("MLP-classweight", "cw"), ("MLP-focal", "focal")]
        ce_probs = None
        for name, kind in jobs:
            tag = f"{OUT}/runs/seed{seed}_{dname}_{name}.json"
            cs_done = os.path.exists(f"{OUT}/runs/seed{seed}_{dname}_MLP-costsensitive.json")
            if os.path.exists(tag) and (name != "MLP-CE" or cs_done):
                continue
            t0 = time.time()
            if name == "XGBoost":
                m = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                                  random_state=seed, objective="multi:softprob").fit(XT, yT)
                res = evaluate(m.predict(Xte), yte, m.predict(Xho), yr_ho); size = None
            else:
                mdl = train(XT, yT, Xva, yva, loss="focal" if kind == "focal" else "ce", cw=cw if kind == "cw" else None, seed=seed)
                run, size = int8_probs(mdl, XT, Xte)
                Pte, Pho = run(Xte), run(Xho)
                res = evaluate(Pte.argmax(1), yte, Pho.argmax(1), yr_ho)
                if kind == "ce":
                    ce_probs = (run(Xva), Pte, Pho)
            res.update(seed=seed, data=dname, model=name, int8_bytes=size, train_s=time.time() - t0, n_train=int(len(yT)))
            if name.startswith("MLP") and seed == SEEDS[0]:
                res["confusion"] = confusion_matrix(yte, (Pte.argmax(1)), labels=range(K)).tolist()
            json.dump(res, open(tag, "w"))
            print(f"seed {seed} {dname:8s} {name:16s} acc {res['accuracy']:.4f} macroF1 {res['macro_f1']:.4f} "
                  f"F1 Web {res['F1_Web']:.3f} BF {res['F1_BruteForce']:.3f} | holdout R Web {res['holdoutR_Web']} BF {res['holdoutR_BruteForce']}", flush=True)
        tag = f"{OUT}/runs/seed{seed}_{dname}_MLP-costsensitive.json"
        if ce_probs is not None and not os.path.exists(tag):
            Pva, Pte, Pho = ce_probs
            b = tune_offsets(Pva, yva)
            adj = lambda P: (np.log(np.clip(P, 1e-4, 1)) + b).argmax(1)
            res = evaluate(adj(Pte), yte, adj(Pho), yr_ho)
            res.update(seed=seed, data=dname, model="MLP-costsensitive", offsets=b.tolist(), n_train=int(len(yT)))
            if seed == SEEDS[0]:
                res["confusion"] = confusion_matrix(yte, adj(Pte), labels=range(K)).tolist()
            json.dump(res, open(tag, "w"))
            print(f"seed {seed} {dname:8s} MLP-costsensitive acc {res['accuracy']:.4f} macroF1 {res['macro_f1']:.4f} "
                  f"F1 Web {res['F1_Web']:.3f} BF {res['F1_BruteForce']:.3f} | holdout R Web {res['holdoutR_Web']} BF {res['holdoutR_BruteForce']}", flush=True)
print("E2_DONE", flush=True)
