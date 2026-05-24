"""Resumable, memory-aware: ablation + repeated runs + error visualisation.

Skips the ROC section — already saved to results/roc_auc_eer.json.
Drops every array as soon as it is consumed, so peak memory stays under 1.5 GB.
"""
import gc
import time
import joblib
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from features import load_signatures, split_users, filter_pairs_by_users
from models import get_models, name_to_filename

DATA = "data/combined"
RESULTS = Path("results")
MODELS = Path("models")
FAST_MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]


# Memory-tight pair builder — same logic as features.pair_features() but parametrised.
def pair_vec(a, b, channels):
    parts = []
    diff = a - b
    if "abs" in channels:     parts.append(np.abs(diff))
    if "sq"  in channels:     parts.append(diff ** 2)
    if "prod" in channels:    parts.append(a * b)
    if "scalars" in channels:
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
        parts.append(np.array([np.linalg.norm(diff), np.dot(a, b) / denom]))
    return np.concatenate(parts).astype(np.float32)


def gen_pairs(users, n_per_user, seed, channels, allowed_users=None):
    """Generate only pairs whose both endpoints are in allowed_users (saves memory)."""
    rng = np.random.RandomState(seed)
    n_pos = n_per_user // 2
    n_neg = n_per_user - n_pos
    n_neg_a = n_neg // 2
    n_neg_b = n_neg - n_neg_a
    user_ids = sorted(users.keys())
    allowed = set(int(u) for u in (allowed_users if allowed_users is not None else user_ids))

    X, y = [], []
    for uid in user_ids:
        if uid not in allowed: continue
        gen, forg = users[uid]["genuine"], users[uid]["forged"]
        others_in = [u for u in user_ids if u != uid and u in allowed]

        if len(gen) >= 2:
            for _ in range(n_pos):
                i, j = rng.choice(len(gen), size=2, replace=False)
                X.append(pair_vec(gen[i], gen[j], channels)); y.append(1)
        if gen and forg:
            for _ in range(n_neg_a):
                i = rng.randint(len(gen)); j = rng.randint(len(forg))
                X.append(pair_vec(gen[i], forg[j], channels)); y.append(0)
        if gen and others_in:
            for _ in range(n_neg_b):
                other = others_in[rng.randint(len(others_in))]
                og = users[other]["genuine"]
                if not og: continue
                i = rng.randint(len(gen)); j = rng.randint(len(og))
                X.append(pair_vec(gen[i], og[j], channels)); y.append(0)
    return np.array(X), np.array(y)


def m_dict(y_true, y_pred):
    n_neg = max((y_true == 0).sum(), 1); n_pos = max((y_true == 1).sum(), 1)
    far = ((y_pred == 1) & (y_true == 0)).sum() / n_neg * 100
    frr = ((y_pred == 0) & (y_true == 1)).sum() / n_pos * 100
    return {"accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "far": far, "frr": frr}


def train_eval(X_tr, y_tr, X_te, y_te, model_name):
    model = get_models()[model_name]
    t0 = time.time()
    model.fit(X_tr, y_tr)
    m = m_dict(y_te, model.predict(X_te))
    return {**m, "fit_s": time.time() - t0}


# ============================================================
print("Loading signatures (HOG extraction)...")
t0 = time.time()
users = load_signatures(DATA)
all_uids = sorted(users.keys())
print(f"  {len(users)} users, {time.time() - t0:.1f}s\n")

# ============================================================
# 1. Ablation
# ============================================================
print("=" * 60)
print(" Ablation: feature-channel configurations")
print("=" * 60)

ABLATION = [
    ("Abs diff only",          ["abs"]),
    ("+ squared diff",         ["abs", "sq"]),
    ("+ element-wise product", ["abs", "sq", "prod"]),
    ("+ L2 + cosine scalars",  ["abs", "sq", "prod", "scalars"]),
]
tr_u, te_u = split_users(all_uids, 0.2, 42)
ablation_rows = []

for cfg_name, channels in ABLATION:
    print(f"\n  Config: {cfg_name}")
    X_tr, y_tr = gen_pairs(users, 100, 42, channels, tr_u)
    X_te, y_te = gen_pairs(users, 100, 42, channels, te_u)
    print(f"    train={X_tr.shape}, test={X_te.shape}")
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32, copy=False)
    X_te = sc.transform(X_te).astype(np.float32, copy=False)
    for name in FAST_MODELS:
        r = train_eval(X_tr, y_tr, X_te, y_te, name)
        ablation_rows.append({"Config": cfg_name, "Model": name, **r})
        print(f"    {name:<22} acc={r['accuracy']:.4f}  F1={r['f1']:.4f}  FAR={r['far']:.2f}%  ({r['fit_s']:.1f}s)", flush=True)
    del X_tr, y_tr, X_te, y_te, sc
    gc.collect()

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(RESULTS / "ablation_table.csv", index=False)
with open(RESULTS / "ablation_table.md", "w") as f:
    f.write(ablation_df.to_markdown(index=False, floatfmt=".4f"))
print(f"\n  saved → results/ablation_table.csv")

# ============================================================
# 2. Repeated runs (5 seeds)
# ============================================================
print()
print("=" * 60)
print(" Repeated runs (5 seeds, full rich features, fast models)")
print("=" * 60)

SEEDS = [42, 7, 13, 21, 100]
rep_rows = []
full_channels = ["abs", "sq", "prod", "scalars"]

for seed in SEEDS:
    print(f"\n  seed={seed}")
    tu, ev = split_users(all_uids, 0.2, seed)
    X_tr, y_tr = gen_pairs(users, 100, seed, full_channels, tu)
    X_te, y_te = gen_pairs(users, 100, seed, full_channels, ev)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32, copy=False)
    X_te = sc.transform(X_te).astype(np.float32, copy=False)
    for name in FAST_MODELS:
        r = train_eval(X_tr, y_tr, X_te, y_te, name)
        rep_rows.append({"seed": seed, "Model": name, **r})
        print(f"    {name:<22} acc={r['accuracy']:.4f}  FAR={r['far']:.2f}%  FRR={r['frr']:.2f}%", flush=True)
    del X_tr, y_tr, X_te, y_te, sc
    gc.collect()

rep_df = pd.DataFrame(rep_rows)
rep_df.to_csv(RESULTS / "repeated_runs_raw.csv", index=False)
summary = rep_df.groupby("Model").agg(
    acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
    f1_mean=("f1", "mean"),       f1_std=("f1", "std"),
    far_mean=("far", "mean"),     far_std=("far", "std"),
    frr_mean=("frr", "mean"),     frr_std=("frr", "std"),
).reset_index()
summary.to_csv(RESULTS / "repeated_runs_summary.csv", index=False)
print(f"\n  Summary across {len(SEEDS)} seeds:")
for _, r in summary.iterrows():
    print(f"    {r['Model']:<22} acc = {r['acc_mean']:.4f} ± {r['acc_std']:.4f}   "
          f"FAR = {r['far_mean']:.2f}% ± {r['far_std']:.2f}%   "
          f"FRR = {r['frr_mean']:.2f}% ± {r['frr_std']:.2f}%")

# ============================================================
# 3. Error visualisation
# ============================================================
print()
print("=" * 60)
print(" Qualitative error examples (SVM predictions on canonical test set)")
print("=" * 60)

# Rebuild canonical test set (seed=42, full features) and run SVM
tu, ev = split_users(all_uids, 0.2, 42)
X_te_full, y_te_full = gen_pairs(users, 100, 42, full_channels, ev)
# Also we need the (ua, ub) per pair — re-run gen_pairs with tracking
def gen_pairs_tracked(users, n_per_user, seed, channels, allowed):
    rng = np.random.RandomState(seed)
    n_pos, n_neg = n_per_user // 2, n_per_user - n_per_user // 2
    n_a, n_b = n_neg // 2, n_neg - n_neg // 2
    X, y, pu, kinds = [], [], [], []
    user_ids = sorted(users.keys())
    allowed_s = set(int(u) for u in allowed)
    for uid in user_ids:
        if uid not in allowed_s: continue
        gen, forg = users[uid]["genuine"], users[uid]["forged"]
        others_in = [u for u in user_ids if u != uid and u in allowed_s]
        if len(gen) >= 2:
            for _ in range(n_pos):
                i, j = rng.choice(len(gen), size=2, replace=False)
                X.append(pair_vec(gen[i], gen[j], channels)); y.append(1); pu.append((uid, uid, i, j)); kinds.append("pos")
        if gen and forg:
            for _ in range(n_a):
                i = rng.randint(len(gen)); j = rng.randint(len(forg))
                X.append(pair_vec(gen[i], forg[j], channels)); y.append(0); pu.append((uid, uid, i, j)); kinds.append("forg")
        if gen and others_in:
            for _ in range(n_b):
                other = others_in[rng.randint(len(others_in))]
                og = users[other]["genuine"]
                if not og: continue
                i = rng.randint(len(gen)); j = rng.randint(len(og))
                X.append(pair_vec(gen[i], og[j], channels)); y.append(0); pu.append((uid, other, i, j)); kinds.append("other")
    return np.array(X), np.array(y), pu, kinds

X_track, y_track, pu_track, kinds_track = gen_pairs_tracked(users, 100, 42, full_channels, ev)
scaler = joblib.load(MODELS / "scaler.pkl")
X_scaled = scaler.transform(X_track).astype(np.float32, copy=False)
svm = joblib.load(MODELS / name_to_filename("SVM (RBF)"))
y_pred = svm.predict(X_scaled)
y_proba = svm.predict_proba(X_scaled)[:, 1]

# Get original image paths for each user
NAME_RE = re.compile(r"^(original|forgeries)_(\d{3})_(\d{2})\.png$")
user_imgs = {}
for sub, key in [("full_org", "genuine"), ("full_forg", "forged")]:
    folder = Path(DATA) / sub
    if not folder.exists(): continue
    for f in sorted(folder.iterdir()):
        m = NAME_RE.match(f.name)
        if not m: continue
        uid = int(m.group(2))
        user_imgs.setdefault(uid, {"genuine": [], "forged": []})[key].append(f)

# Categorise predictions
cats = {"TP": [], "TN": [], "FP (FAR)": [], "FN (FRR)": []}
for idx, ((ua, ub, ia, ib), kind, yt, yp, p) in enumerate(
        zip(pu_track, kinds_track, y_track, y_pred, y_proba)):
    if yt == 1 and yp == 1: c = "TP"
    elif yt == 0 and yp == 0: c = "TN"
    elif yt == 0 and yp == 1: c = "FP (FAR)"
    else: c = "FN (FRR)"
    cats[c].append((ua, ub, ia, ib, kind, p))

# Pick the most-confident example per category
def pick(lst, reverse=True):
    if not lst: return None
    return max(lst, key=lambda x: x[5] if reverse else -x[5])

examples = {}
for c, lst in cats.items():
    if not lst: continue
    ex = pick(lst, reverse=(c in ("TP", "FP (FAR)")))
    ua, ub, ia, ib, kind, p = ex
    if kind == "pos":
        img_a = user_imgs[ua]["genuine"][ia]
        img_b = user_imgs[ua]["genuine"][ib]
    elif kind == "forg":
        img_a = user_imgs[ua]["genuine"][ia]
        img_b = user_imgs[ua]["forged"][ib]
    else:  # other
        img_a = user_imgs[ua]["genuine"][ia]
        img_b = user_imgs[ub]["genuine"][ib]
    examples[c] = {"ua": ua, "ub": ub, "kind": kind, "prob": p,
                   "img_a": img_a, "img_b": img_b}
    print(f"  {c:<10}  users=({ua:03d},{ub:03d})  kind={kind:<6}  conf={p:.3f}")

# Plot
fig, axes = plt.subplots(len(examples), 2, figsize=(9, 2.7 * len(examples)))
if len(examples) == 1: axes = axes.reshape(1, -1)
titles = {
    "TP": "(a) True Positive — same-author pair correctly accepted",
    "TN": "(b) True Negative — forged / impostor pair correctly rejected",
    "FP (FAR)": "(c) False Acceptance — forged pair wrongly accepted (security failure)",
    "FN (FRR)": "(d) False Rejection — genuine pair wrongly rejected (usability failure)",
}
for row, (c, ex) in enumerate(examples.items()):
    axes[row][0].imshow(Image.open(ex["img_a"]), cmap="gray")
    axes[row][0].set_title(f"User {ex['ua']:03d}", fontsize=10)
    axes[row][0].set_xticks([]); axes[row][0].set_yticks([])
    axes[row][1].imshow(Image.open(ex["img_b"]), cmap="gray")
    other_label = f"User {ex['ub']:03d}"
    if ex["kind"] == "forg": other_label += " (forgery)"
    elif ex["kind"] == "pos": other_label += " (genuine)"
    elif ex["kind"] == "other": other_label += " (different signer)"
    axes[row][1].set_title(other_label, fontsize=10)
    axes[row][1].set_xticks([]); axes[row][1].set_yticks([])
    axes[row][0].text(-0.18, 0.5, titles[c] + f"\nSVM confidence = {ex['prob']:.3f}",
                      transform=axes[row][0].transAxes,
                      fontsize=10, ha="right", va="center")

plt.tight_layout()
plt.savefig(RESULTS / "error_examples.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"\n  saved → results/error_examples.png")

print()
print("=" * 60)
print(" Done.")
print("   results/ablation_table.csv  /.md")
print("   results/repeated_runs_summary.csv  raw.csv")
print("   results/error_examples.png")
print("=" * 60)
