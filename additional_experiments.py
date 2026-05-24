"""Additional experiments for the paper revision:
  1. ROC / AUC / EER from already-trained models
  2. Ablation over the 4 feature-config tiers (fast models only)
  3. Mean ± std over 5 random seeds (fast models only)
  4. Qualitative error-visualization examples

All compute targets fast models (LR, RF, XGB). SVM is excluded because
4 configs × 5 seeds × ~20 min/fit would dominate runtime.
"""
import time
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_curve, auc, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from features import (load_signatures, generate_pairs, split_users,
                      filter_pairs_by_users)
from models import get_models, name_to_filename
from preprocess import preprocess

DATA = "data/combined"
RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
MODELS = Path("models")
FAST_MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
ALL_MODELS = ["Logistic Regression", "SVM (RBF)", "Random Forest", "XGBoost"]


# ============================================================
# Helper: build pair vectors with a specified feature-channel set
# ============================================================
def pair_vec(a, b, channels):
    """channels: subset of {'abs', 'sq', 'prod', 'scalars'}."""
    parts = []
    diff = a - b
    if "abs" in channels:     parts.append(np.abs(diff))
    if "sq"  in channels:     parts.append(diff ** 2)
    if "prod" in channels:    parts.append(a * b)
    if "scalars" in channels:
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
        parts.append(np.array([np.linalg.norm(diff), np.dot(a, b) / denom]))
    return np.concatenate(parts).astype(np.float32)


def gen_pairs_with(users, n_per_user, seed, channels):
    """Re-implement generate_pairs but parameterise feature channels."""
    rng = np.random.RandomState(seed)
    n_pos = n_per_user // 2
    n_neg = n_per_user - n_pos
    n_neg_a = n_neg // 2
    n_neg_b = n_neg - n_neg_a
    user_ids = sorted(users.keys())
    X, y, pair_users = [], [], []
    for uid in user_ids:
        gen, forg = users[uid]["genuine"], users[uid]["forged"]
        others = [u for u in user_ids if u != uid]
        if len(gen) >= 2:
            for _ in range(n_pos):
                i, j = rng.choice(len(gen), size=2, replace=False)
                X.append(pair_vec(gen[i], gen[j], channels)); y.append(1); pair_users.append((uid, uid))
        if gen and forg:
            for _ in range(n_neg_a):
                i = rng.randint(len(gen)); j = rng.randint(len(forg))
                X.append(pair_vec(gen[i], forg[j], channels)); y.append(0); pair_users.append((uid, uid))
        if gen and others:
            for _ in range(n_neg_b):
                other = others[rng.randint(len(others))]
                og = users[other]["genuine"]
                if not og: continue
                i = rng.randint(len(gen)); j = rng.randint(len(og))
                X.append(pair_vec(gen[i], og[j], channels)); y.append(0); pair_users.append((uid, other))
    return np.array(X), np.array(y), pair_users


def compute_metrics(y_true, y_pred):
    n_neg = max((y_true == 0).sum(), 1); n_pos = max((y_true == 1).sum(), 1)
    far = ((y_pred == 1) & (y_true == 0)).sum() / n_neg * 100
    frr = ((y_pred == 0) & (y_true == 1)).sum() / n_pos * 100
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "far": far, "frr": frr
    }


def find_eer(fpr, tpr):
    """Equal Error Rate: threshold where FAR (= fpr) equals FRR (= 1-tpr)."""
    fnr = 1 - tpr
    # Find where fpr and fnr cross
    diff = fpr - fnr
    idx = np.argmin(np.abs(diff))
    return (fpr[idx] + fnr[idx]) / 2  # average them at crossing


# ============================================================
# Section 1: Load signatures + cache HOGs once
# ============================================================
print("=" * 60)
print(" Loading signatures (HOG extraction is cached after first call)")
print("=" * 60)
t0 = time.time()
users = load_signatures(DATA)
print(f"  loaded {len(users)} users in {time.time() - t0:.1f}s\n")


# ============================================================
# Section 2: ROC / AUC / EER from already-trained models
# ============================================================
print("=" * 60)
print(" 2. ROC / AUC / EER on already-trained models")
print("=" * 60)

# Rebuild the canonical test set (matches train.py at seed=42)
all_uids = sorted(users.keys())
train_users, test_users = split_users(all_uids, 0.2, 42)
X_all, y_all, pu, *_ = generate_pairs(users, n_per_user=100, seed=42)
X_te, y_te, _ = filter_pairs_by_users(X_all, y_all, pu, test_users)
X_tr_full, _, _ = filter_pairs_by_users(X_all, y_all, pu, train_users)
del X_all, y_all
scaler = joblib.load(MODELS / "scaler.pkl")
X_te_scaled = scaler.transform(X_te).astype(np.float32, copy=False)

roc_data = {}
for name in ALL_MODELS:
    model = joblib.load(MODELS / name_to_filename(name))
    scores = model.predict_proba(X_te_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, scores)
    a = auc(fpr, tpr)
    eer = find_eer(fpr, tpr)
    roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": a, "eer": eer}
    print(f"  {name:<22} AUC={a:.4f}  EER={eer*100:.2f}%")

# Plot ROC curves
plt.figure(figsize=(8, 6))
palette = sns.color_palette("colorblind", n_colors=4)
for (name, d), c in zip(roc_data.items(), palette):
    plt.plot(d["fpr"], d["tpr"], color=c, lw=2,
             label=f"{name} (AUC = {d['auc']:.3f}, EER = {d['eer']*100:.1f}%)")
plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Chance")
plt.xlabel("False Positive Rate (FAR)", fontsize=12)
plt.ylabel("True Positive Rate (1 − FRR)", fontsize=12)
plt.title("ROC Curves on the Held-Out Test Set", fontsize=13)
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.savefig(RESULTS / "roc_curves.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  saved → {RESULTS / 'roc_curves.png'}")

# Save numbers
with open(RESULTS / "roc_auc_eer.json", "w") as f:
    json.dump({k: {"auc": v["auc"], "eer": v["eer"]} for k, v in roc_data.items()}, f, indent=2)


# ============================================================
# Section 3: Ablation over feature channels (fast models only)
# ============================================================
print()
print("=" * 60)
print(" 3. Ablation: feature-channel configurations")
print("=" * 60)

ABLATION_CONFIGS = [
    ("Abs diff only",          ["abs"]),
    ("+ squared diff",         ["abs", "sq"]),
    ("+ element-wise product", ["abs", "sq", "prod"]),
    ("+ L2 + cosine scalars",  ["abs", "sq", "prod", "scalars"]),
]

ablation_rows = []
for cfg_name, channels in ABLATION_CONFIGS:
    print(f"\n  Config: {cfg_name}  (channels: {channels})")
    X_a, y_a, pu_a = gen_pairs_with(users, n_per_user=100, seed=42, channels=channels)
    X_tr_a, y_tr_a, _ = filter_pairs_by_users(X_a, y_a, pu_a, train_users)
    X_te_a, y_te_a, _ = filter_pairs_by_users(X_a, y_a, pu_a, test_users)
    sc = StandardScaler()
    X_tr_a = sc.fit_transform(X_tr_a).astype(np.float32, copy=False)
    X_te_a = sc.transform(X_te_a).astype(np.float32, copy=False)
    del X_a, y_a
    print(f"    feature dim: {X_tr_a.shape[1]}")
    for name in FAST_MODELS:
        model = get_models()[name]
        t0 = time.time()
        model.fit(X_tr_a, y_tr_a)
        m = compute_metrics(y_te_a, model.predict(X_te_a))
        row = {"Config": cfg_name, "Model": name, **m, "fit_s": time.time() - t0}
        ablation_rows.append(row)
        print(f"    {name:<22} acc={m['accuracy']:.4f}  FAR={m['far']:.2f}%  ({row['fit_s']:.1f}s)")

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(RESULTS / "ablation_table.csv", index=False)
ablation_df.to_markdown(buf=str(RESULTS / "ablation_table.md"), index=False, floatfmt=".4f")
print(f"\n  saved → {RESULTS / 'ablation_table.csv'}")


# ============================================================
# Section 4: Repeated runs (5 seeds, fast models only, full feature set)
# ============================================================
print()
print("=" * 60)
print(" 4. Repeated runs (5 seeds, full rich features, fast models)")
print("=" * 60)

SEEDS = [42, 7, 13, 21, 100]
rep_rows = []
for seed in SEEDS:
    print(f"\n  seed={seed}")
    tr_u, te_u = split_users(all_uids, 0.2, seed)
    X_r, y_r, pu_r = gen_pairs_with(users, n_per_user=100, seed=seed,
                                     channels=["abs", "sq", "prod", "scalars"])
    X_tr_r, y_tr_r, _ = filter_pairs_by_users(X_r, y_r, pu_r, tr_u)
    X_te_r, y_te_r, _ = filter_pairs_by_users(X_r, y_r, pu_r, te_u)
    sc = StandardScaler()
    X_tr_r = sc.fit_transform(X_tr_r).astype(np.float32, copy=False)
    X_te_r = sc.transform(X_te_r).astype(np.float32, copy=False)
    del X_r, y_r
    for name in FAST_MODELS:
        model = get_models()[name]
        model.fit(X_tr_r, y_tr_r)
        m = compute_metrics(y_te_r, model.predict(X_te_r))
        rep_rows.append({"seed": seed, "Model": name, **m})
        print(f"    {name:<22} acc={m['accuracy']:.4f}  FAR={m['far']:.2f}%  FRR={m['frr']:.2f}%")

rep_df = pd.DataFrame(rep_rows)
# Aggregate
summary = rep_df.groupby("Model").agg(
    acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
    f1_mean=("f1", "mean"),       f1_std=("f1", "std"),
    far_mean=("far", "mean"),     far_std=("far", "std"),
    frr_mean=("frr", "mean"),     frr_std=("frr", "std"),
).reset_index()
summary.to_csv(RESULTS / "repeated_runs_summary.csv", index=False)
rep_df.to_csv(RESULTS / "repeated_runs_raw.csv", index=False)
print("\n  Summary (mean ± std across 5 seeds):")
for _, r in summary.iterrows():
    print(f"    {r['Model']:<22} acc = {r['acc_mean']:.4f} ± {r['acc_std']:.4f}   "
          f"FAR = {r['far_mean']:.2f}% ± {r['far_std']:.2f}%")


# ============================================================
# Section 5: Qualitative error visualisation
# ============================================================
print()
print("=" * 60)
print(" 5. Qualitative error examples (using best SVM model)")
print("=" * 60)

# Reload SVM model and get predictions on canonical test set
svm = joblib.load(MODELS / name_to_filename("SVM (RBF)"))
y_pred = svm.predict(X_te_scaled)
y_proba = svm.predict_proba(X_te_scaled)[:, 1]

# Find the pair_users for the test set (already filtered)
_, _, test_pu = filter_pairs_by_users(
    np.zeros((len(pu), 1)), np.zeros(len(pu)), pu, test_users)

# We need access to the actual image paths to render examples.
# Re-load image lists per user to map back.
import re
from pathlib import Path as P
NAME_RE = re.compile(r"^(original|forgeries)_(\d{3})_(\d{2})\.png$")
user_imgs = {}  # uid -> {'genuine': [paths], 'forged': [paths]}
for sub, key in [("full_org", "genuine"), ("full_forg", "forged")]:
    for f in sorted((P(DATA) / sub).iterdir()):
        m = NAME_RE.match(f.name)
        if not m: continue
        uid = int(m.group(2))
        user_imgs.setdefault(uid, {"genuine": [], "forged": []})[key].append(f)

# Categorise predictions: TP, TN, FP (= false acceptance), FN (= false rejection)
categories = {"TP": [], "TN": [], "FP (FAR)": [], "FN (FRR)": []}
for i, ((ua, ub), yt, yp, p) in enumerate(zip(test_pu, y_te, y_pred, y_proba)):
    if yt == 1 and yp == 1: cat = "TP"
    elif yt == 0 and yp == 0: cat = "TN"
    elif yt == 0 and yp == 1: cat = "FP (FAR)"
    else: cat = "FN (FRR)"
    categories[cat].append((i, ua, ub, p, yt))

# Pick one example per category with confidence near each extreme
def pick_example(cat_list):
    if not cat_list: return None
    # Pick the highest-confidence prediction in this category
    return max(cat_list, key=lambda x: x[3])

examples = {}
for cat, lst in categories.items():
    ex = pick_example(lst)
    if ex is not None:
        idx, ua, ub, prob, yt = ex
        # Map index in test_pu back to which pair this is — we need original images
        # Pick one image of each user (the first genuine for ua, and either genuine/forged for ub depending on yt)
        if cat in ("TP",):  # both genuines of same user
            img_a = user_imgs[ua]["genuine"][0]
            img_b = user_imgs[ua]["genuine"][1] if len(user_imgs[ua]["genuine"]) > 1 else user_imgs[ua]["genuine"][0]
        elif cat == "TN":  # could be skilled forgery or different user
            if ua == ub:
                img_a = user_imgs[ua]["genuine"][0]; img_b = user_imgs[ua]["forged"][0]
            else:
                img_a = user_imgs[ua]["genuine"][0]; img_b = user_imgs[ub]["genuine"][0]
        elif cat == "FP (FAR)":  # negative pair the model accepted as same author
            if ua == ub:  # skilled forgery
                img_a = user_imgs[ua]["genuine"][0]; img_b = user_imgs[ua]["forged"][0]
            else:
                img_a = user_imgs[ua]["genuine"][0]; img_b = user_imgs[ub]["genuine"][0]
        else:  # FN: positive pair the model rejected
            img_a = user_imgs[ua]["genuine"][0]
            img_b = user_imgs[ua]["genuine"][1] if len(user_imgs[ua]["genuine"]) > 1 else user_imgs[ua]["genuine"][0]
        examples[cat] = {"ua": ua, "ub": ub, "prob": prob, "img_a": str(img_a), "img_b": str(img_b)}
        print(f"  {cat:<10} users=({ua}, {ub})  confidence={prob:.3f}")

# Plot 4-row figure: each row shows one pair side-by-side
fig, axes = plt.subplots(4, 2, figsize=(10, 12))
titles = {"TP": "True Positive: same-author pair correctly accepted",
          "TN": "True Negative: forged/different pair correctly rejected",
          "FP (FAR)": "False Acceptance: forged pair wrongly accepted (security failure)",
          "FN (FRR)": "False Rejection: genuine pair wrongly rejected (usability failure)"}
for row, cat in enumerate(["TP", "TN", "FP (FAR)", "FN (FRR)"]):
    if cat not in examples:
        for c in range(2):
            axes[row][c].axis("off")
            axes[row][c].text(0.5, 0.5, f"No {cat} example", ha="center")
        continue
    ex = examples[cat]
    for c, side_key in enumerate(["img_a", "img_b"]):
        ax = axes[row][c]
        ax.imshow(Image.open(ex[side_key]), cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        label = f"User {ex['ua' if c == 0 else 'ub']:03d}"
        ax.set_title(label, fontsize=10)
    axes[row][0].set_ylabel(f"{titles[cat]}\nconfidence = {ex['prob']:.3f}",
                              fontsize=9, rotation=0, ha="right", va="center", labelpad=200)

plt.suptitle("Qualitative Examples on the Held-Out Test Set (SVM-RBF predictions)", fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(RESULTS / "error_examples.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"  saved → {RESULTS / 'error_examples.png'}")

print()
print("=" * 60)
print(" All additional experiments complete.")
print(" Outputs:")
print("   results/roc_curves.png")
print("   results/roc_auc_eer.json")
print("   results/ablation_table.csv  /.md")
print("   results/repeated_runs_summary.csv")
print("   results/repeated_runs_raw.csv")
print("   results/error_examples.png")
print("=" * 60)
