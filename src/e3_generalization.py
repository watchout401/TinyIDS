"""E3: generalization under stricter splits (8-class, IAT excluded as a feature).

Three split protocols on the same 25 CSV files x 40,000 rows (identical to the 1M-flow sample):
  random   - stratified 70/15/15 split of all rows (reference, as in the original paper)
  filewise - whole CSV files assigned to train (17) / validation (4) / test (4), re-drawn per seed
  timeblock- per-class capture-time blocks: within each class, rows are ordered by IAT, which behaves as
             a capture timestamp in this release (Aziz et al., 2026); the highest 15% of each class's IAT
             range is the test set, the next 15% validation, the rest training. Every class is present in
             every split, but test flows come from a capture period not seen in training.
Scaling, feature selection and balancing are fitted on the training part only. IAT is never a feature.
"""
import os, glob, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
E = os.environ.get
DATA_DIR = E("DATA_DIR", "/kaggle/input/unb-cic-iot-dataset/wataiData/csv/CICIoT2023")
OUT = E("OUT", "/content/drive/MyDrive/TinyIDS_revision/E3_generalization")
SEEDS = [int(s) for s in E("SEEDS", "42,7,2027,11,123").split(",")]
SPLITS = E("SPLITS", "random,filewise,timeblock").split(",")
EPOCHS = int(E("EPOCHS", "30")); TOP_K = 20; CAP, FLOOR = 60_000, 5_000
N_FILES, ROWS = int(E("MAX_FILES", "25")), int(E("ROWS_PER_FILE", "40000"))
EXCL = [f for f in E("EXCLUDE", "").split(",") if f]; TAG = E("TAG", "")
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

cache = f"{OUT}/sample_with_files.parquet"
if os.path.exists(cache):
    df = pd.read_parquet(cache)
else:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    pick = sorted(np.random.default_rng(42).choice(len(files), min(N_FILES, len(files)), replace=False))
    parts = []
    for n, fi in enumerate(pick):
        d = pd.read_csv(files[fi]); d = d.sample(n=min(ROWS, len(d)), random_state=42 + n); d["file_idx"] = fi
        parts.append(d)
    df = pd.concat(parts, ignore_index=True); df.to_parquet(cache)
df = df.replace([np.inf, -np.inf], np.nan).dropna()
classes = sorted(set(TO_8.values())); cid = {c: i for i, c in enumerate(classes)}; K = len(classes)
feat_all = [c for c in df.columns if c not in ("label", "IAT", "file_idx")]
feats = [c for c in feat_all if df[c].nunique() > 1 and c not in EXCL]
y_all = df["label"].map(TO_8).map(cid).values
X_all = df[feats].values.astype(np.float32)
iat, fidx = df["IAT"].values, df["file_idx"].values
lab34 = pd.factorize(df["label"])[0]
print("rows", len(df), "files", len(np.unique(fidx)), flush=True)

import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
slog = lambda a: np.sign(a) * np.log1p(np.abs(a))

def split(kind, seed):
    idx = np.arange(len(y_all))
    if kind == "random":
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_all, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y_all[tmp], random_state=seed)
    elif kind == "filewise":
        fs = np.random.default_rng(seed).permutation(np.unique(fidx))
        te_f, va_f = set(fs[:4]), set(fs[4:8])
        te = idx[np.isin(fidx, list(te_f))]; va = idx[np.isin(fidx, list(va_f))]
        tr = idx[~np.isin(fidx, list(te_f | va_f))]
    else:
        grp = lab34 if kind == "timeblock34" else y_all
        rng = np.random.default_rng(seed); tr, va, te = [], [], []
        for c in np.unique(grp):
            ic = idx[grp == c]
            o = ic[np.lexsort((rng.random(len(ic)), iat[ic]))]
            n = len(o); a, b = int(0.70 * n), int(0.85 * n)
            tr.append(o[:a]); va.append(o[a:b]); te.append(o[b:])
        tr, va, te = map(np.concatenate, (tr, va, te))
    return tr, va, te

def balance(X, y, seed):
    cnt = np.bincount(y, minlength=K)
    X, y = RandomUnderSampler(sampling_strategy={c: min(n, CAP) for c, n in enumerate(cnt) if n}, random_state=seed).fit_resample(X, y)
    cnt = np.bincount(y, minlength=K); k = max(1, min(5, cnt[cnt > 0].min() - 1))
    X, y = SMOTE(sampling_strategy={c: max(n, FLOOR) for c, n in enumerate(cnt) if n}, k_neighbors=k, random_state=seed).fit_resample(X, y)
    return X.astype(np.float32), y

def mlp_int8(XT, yT, Xva, yva, Xte, seed):
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.layers.Input((TOP_K,)), tf.keras.layers.Dense(64, activation="relu"),
                             tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dense(K, activation="softmax")])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    m.fit(XT, yT, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=512, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)])
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    rep = XT[np.random.default_rng(0).choice(len(XT), 500, replace=False)]
    conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    it = tf.lite.Interpreter(model_content=conv.convert(), num_threads=os.cpu_count())
    i, o = it.get_input_details()[0], it.get_output_details()[0]; s, z = i["quantization"]
    xb = np.clip(np.round(Xte / s + z), -128, 127).astype(np.int8)
    it.resize_tensor_input(i["index"], xb.shape); it.allocate_tensors(); it.set_tensor(i["index"], xb); it.invoke()
    return it.get_tensor(o["index"]).argmax(1)

for seed in SEEDS:
    for kind in SPLITS:
        tags = {n: f"{OUT}/runs/seed{seed}_{kind}{TAG}_{n}.json" for n in ("RandomForest", "XGBoost", "MLP-INT8")}
        if all(os.path.exists(t) for t in tags.values()):
            continue
        tr, va, te = split(kind, seed)
        sc = StandardScaler().fit(slog(X_all[tr])); T = lambda A: sc.transform(slog(A)).astype(np.float32)
        Xtr, Xva, Xte = T(X_all[tr]), T(X_all[va]), T(X_all[te]); ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
        sub = np.random.default_rng(seed).choice(len(Xtr), min(50_000, len(Xtr)), replace=False)
        order = np.argsort(mutual_info_classif(Xtr[sub], ytr[sub], random_state=seed))[::-1][:TOP_K]
        Xtr, Xva, Xte = Xtr[:, order], Xva[:, order], Xte[:, order]
        XT, yT = balance(Xtr, ytr, seed)
        for name in ("RandomForest", "XGBoost", "MLP-INT8"):
            if os.path.exists(tags[name]):
                continue
            t0 = time.time()
            if name == "RandomForest":
                pred = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed).fit(XT, yT).predict(Xte)
            elif name == "XGBoost":
                pred = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                                     random_state=seed, objective="multi:softprob").fit(XT, yT).predict(Xte)
            else:
                pred = mlp_int8(XT, yT, Xva, yva, Xte, seed)
            p, r, f, s = precision_recall_fscore_support(yte, pred, labels=range(K), zero_division=0)
            res = dict(seed=seed, split=kind + TAG, model=name, accuracy=accuracy_score(yte, pred),
                       macro_f1=f1_score(yte, pred, average="macro", labels=range(K), zero_division=0),
                       n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)), train_s=time.time() - t0,
                       selected=[feats[j] for j in order], test_class_counts=[int(v) for v in s],
                       **{f"F1_{classes[c]}": float(f[c]) for c in range(K)})
            json.dump(res, open(tags[name], "w"))
            print(f"seed {seed} {kind:9s} {name:12s} acc {res['accuracy']:.4f} macroF1 {res['macro_f1']:.4f}", flush=True)
print("E3_DONE", flush=True)
