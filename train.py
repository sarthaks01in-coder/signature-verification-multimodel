"""Train all 4 classifiers on the pair-based signature dataset.

Each training pair is a feature vector |hog(a) - hog(b)| with:
  label=1 → "same author" (genuine pair)
  label=0 → "different / forgery" (should be rejected)

Train/test split is by USER, then pairs are filtered so train and test
contain disjoint signers (no leakage).
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

from features import (load_signatures, generate_pairs,
                      split_users, filter_pairs_by_users)
from models import get_models, name_to_filename


def compute_metrics(y_true, y_pred):
    """Standard metrics + signature-specific FAR (forgery accepted) / FRR (genuine rejected)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    far = ((y_pred == 1) & (y_true == 0)).sum() / max(n_neg, 1) * 100
    frr = ((y_pred == 0) & (y_true == 1)).sum() / max(n_pos, 1) * 100
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "FAR (%)":   far,
        "FRR (%)":   frr,
    }


def main():
    ap = argparse.ArgumentParser(description="Pair-based multi-model training.")
    ap.add_argument("--data",            default="data/combined")
    ap.add_argument("--pairs-per-user",  type=int, default=100)
    ap.add_argument("--test-fraction",   type=float, default=0.2)
    ap.add_argument("--output-suffix",   default="")
    ap.add_argument("--seed",            type=int, default=42)
    args = ap.parse_args()

    print("=" * 60)
    print("  PAIR-BASED MULTI-MODEL TRAINING")
    print(f"  data={args.data}  pairs/user={args.pairs_per_user}")
    print(f"  test_fraction={args.test_fraction}  seed={args.seed}  suffix='{args.output_suffix}'")
    print("=" * 60)

    # ----- 1. Load HOG features grouped by user -----
    print(f"\nLoading signatures from {args.data} ...")
    users = load_signatures(args.data)
    all_user_ids = sorted(users.keys())
    n_genuine = sum(len(u["genuine"]) for u in users.values())
    n_forged  = sum(len(u["forged"])  for u in users.values())
    print(f"  Users: {len(all_user_ids)}  Genuine: {n_genuine}  Forged: {n_forged}")

    # ----- 2. User-level split (BEFORE generating pairs) -----
    train_users, test_users = split_users(all_user_ids, args.test_fraction, args.seed)

    # ----- 3. Generate all pairs once, then filter by user membership -----
    print(f"\nGenerating pairs ({args.pairs_per_user} per user) ...")
    pair_out = generate_pairs(users, n_per_user=args.pairs_per_user, seed=args.seed)
    # generate_pairs returns (X, y, pair_users, pair_kinds); we don't need kinds here.
    X_all, y_all, pair_users = pair_out[0], pair_out[1], pair_out[2]

    X_tr, y_tr, _ = filter_pairs_by_users(X_all, y_all, pair_users, train_users)
    X_te, y_te, _ = filter_pairs_by_users(X_all, y_all, pair_users, test_users)
    # Free the full pair tensor before scaling — peak memory at scaling can otherwise OOM
    del X_all, y_all, pair_users, pair_out

    print(f"\nSplit summary:")
    print(f"  Train users: {len(train_users)}  pairs: {len(y_tr)}  "
          f"(pos: {int((y_tr == 1).sum())}, neg: {int((y_tr == 0).sum())})")
    print(f"  Test  users: {len(test_users)}  pairs: {len(y_te)}  "
          f"(pos: {int((y_te == 1).sum())}, neg: {int((y_te == 0).sum())})")

    # ----- 4. Feature scaling (fit on train only, never on test) -----
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32, copy=False)
    X_te = scaler.transform(X_te).astype(np.float32, copy=False)
    joblib.dump(scaler, Path("models") / "scaler.pkl")
    print(f"\nSaved feature scaler: models/scaler.pkl")

    # ----- 5. Train each model, evaluate on held-out test pairs -----
    results = []
    for name, model in get_models().items():
        print(f"\nTraining {name} ...")
        t0 = time.time()
        model.fit(X_tr, y_tr)
        train_time = time.time() - t0

        y_pred = model.predict(X_te)
        m = compute_metrics(y_te, y_pred)

        fname = name_to_filename(name)
        if args.output_suffix:
            fname = fname.replace(".pkl", f"{args.output_suffix}.pkl")
        joblib.dump(model, Path("models") / fname)

        print(f"  ✓ {name}: acc={m['Accuracy']:.4f}, "
              f"FAR={m['FAR (%)']:.2f}%, FRR={m['FRR (%)']:.2f}%  "
              f"(trained in {train_time:.1f}s → models/{fname})")

        results.append({"Model": name, **m, "Train Time (s)": train_time})

    # ----- 5. Comparison table -----
    df = pd.DataFrame(results, columns=[
        "Model", "Accuracy", "Precision", "Recall", "F1",
        "FAR (%)", "FRR (%)", "Train Time (s)",
    ])

    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(tabulate(df, headers="keys", tablefmt="grid",
                   floatfmt=".4f", showindex=False))

    s = args.output_suffix
    csv_path = Path("results") / f"comparison_table{s}.csv"
    md_path  = Path("results") / f"comparison_table{s}.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False, floatfmt=".4f"))
    print(f"\nSaved → {csv_path}")
    print(f"Saved → {md_path}")

    best_acc = df.loc[df["Accuracy"].idxmax()]
    best_far = df.loc[df["FAR (%)"].idxmin()]
    print(f"\n🏆 Best by accuracy: {best_acc['Model']} ({best_acc['Accuracy']:.4f})")
    print(f"🛡  Best by FAR    : {best_far['Model']} ({best_far['FAR (%)']:.2f}%)")


if __name__ == "__main__":
    main()
