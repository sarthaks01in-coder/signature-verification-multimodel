"""Final remaining experiments: 5-seed repeats (LR + RF) + error viz.

XGBoost is excluded from the repeated-seed runs because its fit time on the
31,754-dim feature vector under memory pressure can exceed 1 hour per fit,
making 5 × 1 hour = 5 hours of compute infeasible here. We retain its single
canonical-seed result from train.py's run.
"""
import gc
import time
import joblib
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from features import load_signatures, split_users
from models import get_models, name_to_filename

DATA = "data/combined"
RESULTS = Path("results")
MODELS = Path("models")
REPEAT_MODELS = ["Logistic Regression", "Random Forest"]


def pair_vec(a, b):
    diff = a - b
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
    scalars = np.array([np.linalg.norm(diff), np.dot(a, b) / denom])
    return np.concatenate([np.abs(diff), diff ** 2, a * b, scalars]).astype(np.float32)


def gen_within_set(users, n_per_user, seed, allowed):
    rng = np.random.RandomState(seed)
    n_pos, n_neg = n_per_user // 2, n_per_user - n_per_user // 2
    n_a, n_b = n_neg // 2, n_neg - n_neg // 2
    user_ids = sorted(users.keys())
    allowed_s = set(int(u) for u in allowed)
    X, y, pu, kinds = [], [], [], []
    for uid in user_ids:
        if uid not in allowed_s: continue
        gen, forg = users[uid]["genuine"], users[uid]["forged"]
        others_in = [u for u in user_ids if u != uid and u in allowed_s]
        if len(gen) >= 2:
            for _ in range(n_pos):
                i, j = rng.choice(len(gen), size=2, replace=False)
                X.append(pair_vec(gen[i], gen[j])); y.append(1); pu.append((uid, uid, i, j)); kinds.append("pos")
        if gen and forg:
            for _ in range(n_a):
                i = rng.randint(len(gen)); j = rng.randint(len(forg))
                X.append(pair_vec(gen[i], forg[j])); y.append(0); pu.append((uid, uid, i, j)); kinds.append("forg")
        if gen and others_in:
            for _ in range(n_b):
                other = others_in[rng.randint(len(others_in))]
                og = users[other]["genuine"]
                if not og: continue
                i = rng.randint(len(gen)); j = rng.randint(len(og))
                X.append(pair_vec(gen[i], og[j])); y.append(0); pu.append((uid, other, i, j)); kinds.append("other")
    return np.array(X), np.array(y), pu, kinds


def metrics(y, p):
    nn = max((y == 0).sum(), 1); pp = max((y == 1).sum(), 1)
    far = ((p == 1) & (y == 0)).sum() / nn * 100
    frr = ((p == 0) & (y == 1)).sum() / pp * 100
    return {"accuracy": accuracy_score(y, p), "f1": f1_score(y, p, zero_division=0),
            "far": far, "frr": frr}


# ============================================================
print("Loading HOG features...")
t0 = time.time()
users = load_signatures(DATA)
all_uids = sorted(users.keys())
print(f"  {len(users)} users, {time.time() - t0:.1f}s\n")

# ============================================================
# Section 1: 5-seed repeats (LR + RF only)
# ============================================================
print("=" * 60)
print(" 5-seed repeated runs (Logistic Regression + Random Forest)")
print("=" * 60)

SEEDS = [42, 7, 13, 21, 100]
rep_rows = []

for seed in SEEDS:
    print(f"\n  seed={seed}", flush=True)
    tu, ev = split_users(all_uids, 0.2, seed)
    X_tr, y_tr, *_ = gen_within_set(users, 100, seed, tu)
    X_te, y_te, *_ = gen_within_set(users, 100, seed, ev)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32, copy=False)
    X_te = sc.transform(X_te).astype(np.float32, copy=False)
    for name in REPEAT_MODELS:
        model = get_models()[name]
        t = time.time()
        model.fit(X_tr, y_tr)
        m = metrics(y_te, model.predict(X_te))
        rep_rows.append({"seed": seed, "Model": name, **m, "fit_s": time.time() - t})
        print(f"    {name:<22} acc={m['accuracy']:.4f}  F1={m['f1']:.4f}  "
              f"FAR={m['far']:.2f}%  FRR={m['frr']:.2f}%", flush=True)
    del X_tr, y_tr, X_te, y_te, sc, model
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
print("\n  Summary across 5 seeds:")
for _, r in summary.iterrows():
    print(f"    {r['Model']:<22} acc = {r['acc_mean']:.4f} ± {r['acc_std']:.4f}   "
          f"FAR = {r['far_mean']:.2f}% ± {r['far_std']:.2f}%   "
          f"FRR = {r['frr_mean']:.2f}% ± {r['frr_std']:.2f}%")

# ============================================================
# Section 2: Error visualisation (SVM on canonical test set)
# ============================================================
print()
print("=" * 60)
print(" Qualitative error examples (SVM, canonical seed=42)")
print("=" * 60)

tu, ev = split_users(all_uids, 0.2, 42)
X_te, y_te, pu_te, kinds_te = gen_within_set(users, 100, 42, ev)
scaler = joblib.load(MODELS / "scaler.pkl")
X_te_s = scaler.transform(X_te).astype(np.float32, copy=False)
svm = joblib.load(MODELS / name_to_filename("SVM (RBF)"))
y_pred = svm.predict(X_te_s)
y_proba = svm.predict_proba(X_te_s)[:, 1]

NAME_RE = re.compile(r"^(original|forgeries)_(\d{3})_(\d{2})\.png$")
user_imgs = {}
for sub, key in [("full_org", "genuine"), ("full_forg", "forged")]:
    for f in sorted((Path(DATA) / sub).iterdir()):
        m = NAME_RE.match(f.name)
        if not m: continue
        uid = int(m.group(2))
        user_imgs.setdefault(uid, {"genuine": [], "forged": []})[key].append(f)

cats = {"TP": [], "TN": [], "FP (FAR)": [], "FN (FRR)": []}
for ((ua, ub, ia, ib), kind, yt, yp, p) in zip(pu_te, kinds_te, y_te, y_pred, y_proba):
    if yt == 1 and yp == 1: c = "TP"
    elif yt == 0 and yp == 0: c = "TN"
    elif yt == 0 and yp == 1: c = "FP (FAR)"
    else: c = "FN (FRR)"
    cats[c].append((ua, ub, ia, ib, kind, p))

print(f"  TP={len(cats['TP'])}  TN={len(cats['TN'])}  FP={len(cats['FP (FAR)'])}  FN={len(cats['FN (FRR)'])}")

examples = {}
for c, lst in cats.items():
    if not lst: continue
    # Highest-confidence example of each category
    ex = max(lst, key=lambda x: x[5] if c in ("TP", "FP (FAR)") else -x[5])
    ua, ub, ia, ib, kind, p = ex
    if kind == "pos":
        img_a, img_b = user_imgs[ua]["genuine"][ia], user_imgs[ua]["genuine"][ib]
    elif kind == "forg":
        img_a, img_b = user_imgs[ua]["genuine"][ia], user_imgs[ua]["forged"][ib]
    else:
        img_a, img_b = user_imgs[ua]["genuine"][ia], user_imgs[ub]["genuine"][ib]
    examples[c] = {"ua": ua, "ub": ub, "kind": kind, "prob": p,
                   "img_a": img_a, "img_b": img_b}
    print(f"  {c:<10}  users=({ua:03d},{ub:03d}) kind={kind} conf={p:.3f}")

# Render
fig, axes = plt.subplots(len(examples), 2, figsize=(11, 2.8 * len(examples)))
if len(examples) == 1: axes = axes.reshape(1, -1)
titles = {
    "TP": "(a) True Positive — same-author pair correctly accepted",
    "TN": "(b) True Negative — forged/impostor pair correctly rejected",
    "FP (FAR)": "(c) False Acceptance — forged pair wrongly accepted",
    "FN (FRR)": "(d) False Rejection — genuine pair wrongly rejected",
}
for row, c in enumerate(["TP", "TN", "FP (FAR)", "FN (FRR)"]):
    if c not in examples:
        for col in range(2): axes[row][col].axis("off")
        continue
    ex = examples[c]
    axes[row][0].imshow(Image.open(ex["img_a"]), cmap="gray")
    axes[row][0].set_title(f"User {ex['ua']:03d}  (genuine)", fontsize=10)
    axes[row][0].set_xticks([]); axes[row][0].set_yticks([])

    if   ex["kind"] == "forg":  blab = f"User {ex['ub']:03d}  (forgery)"
    elif ex["kind"] == "pos":   blab = f"User {ex['ub']:03d}  (genuine)"
    else:                        blab = f"User {ex['ub']:03d}  (different signer)"
    axes[row][1].imshow(Image.open(ex["img_b"]), cmap="gray")
    axes[row][1].set_title(blab, fontsize=10)
    axes[row][1].set_xticks([]); axes[row][1].set_yticks([])
    fig.text(0.02, 1 - (row + 0.5) / len(examples), f"{titles[c]}\n  SVM confidence = {ex['prob']:.3f}",
             fontsize=10, ha="left", va="center")

plt.tight_layout(rect=[0.32, 0, 1, 1])
plt.savefig(RESULTS / "error_examples.png", dpi=180, bbox_inches="tight")
plt.close()
print(f"\n  saved → results/error_examples.png")

print()
print("=" * 60)
print(" DONE.")
print("=" * 60)
