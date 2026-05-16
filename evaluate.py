"""Generate comparison plots from the 4 trained models saved by train.py."""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

from features import (load_signatures, generate_pairs,
                      split_users, filter_pairs_by_users)
from models import get_models, name_to_filename


def load_models(suffix: str):
    """Load saved models in the same order as get_models() so plot indices stay aligned."""
    loaded = {}
    for name in get_models().keys():
        fname = name_to_filename(name)
        if suffix:
            fname = fname.replace(".pkl", f"{suffix}.pkl")
        path = Path("models") / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model: {path}. Run train.py first.")
        loaded[name] = joblib.load(path)
    return loaded


def rebuild_test_set(data_dir: str, pairs_per_user: int = 100, seed: int = 42,
                     test_fraction: float = 0.2):
    """Reproduce train.py's pair-based test split (same seed → same users + pairs)."""
    users = load_signatures(data_dir)
    all_uids = sorted(users.keys())
    _, test_users = split_users(all_uids, test_fraction, seed)
    X_all, y_all, pair_users, *_ = generate_pairs(users, n_per_user=pairs_per_user, seed=seed)
    X_te, y_te, _ = filter_pairs_by_users(X_all, y_all, pair_users, test_users)

    # Apply the saved scaler (fit on train only by train.py)
    scaler_path = Path("models") / "scaler.pkl"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        X_te = scaler.transform(X_te).astype(np.float32, copy=False)
    return X_te, y_te


def plot_accuracy(names, accs, out_path):
    order = np.argsort(accs)[::-1]  # best first (top of horizontal bar)
    names_s = [names[i] for i in order]
    accs_s  = [accs[i]  for i in order]

    plt.figure(figsize=(10, 5))
    palette = sns.color_palette("viridis", n_colors=len(names_s))
    bars = plt.barh(names_s, accs_s, color=palette)
    plt.gca().invert_yaxis()  # best on top
    for bar, v in zip(bars, accs_s):
        plt.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{v:.4f}", va="center", fontsize=11)
    plt.xlim(0, 1.0)
    plt.xlabel("Accuracy", fontsize=12)
    plt.title("Model Accuracy Comparison", fontsize=14)
    plt.grid(axis="x", alpha=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_far_frr(names, fars, frrs, out_path):
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, fars, width, label="FAR (%)", color="#d62728")
    plt.bar(x + width / 2, frrs, width, label="FRR (%)", color="#1f77b4")
    plt.xticks(x, names, fontsize=12)
    plt.ylabel("Error rate (%)", fontsize=12)
    plt.title("FAR vs FRR Across Models (Lower is Better)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(axis="y", alpha=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_confusion_matrices(names, cms, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Confusion Matrices for All Models", fontsize=14)
    for ax, name, cm in zip(axes.flat, names, cms):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Forged", "Genuine"], yticklabels=["Forged", "Genuine"])
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",   default="data/combined")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    Path("results").mkdir(exist_ok=True)
    print(f"Loading models (suffix='{args.suffix}') ...")
    models = load_models(args.suffix)

    print(f"Rebuilding test set from {args.data} ...")
    X_te, y_te = rebuild_test_set(args.data)
    print(f"  test size: {X_te.shape[0]} samples\n")

    names, accs, fars, frrs, cms = [], [], [], [], []
    for name, model in models.items():
        y_pred = model.predict(X_te)
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])  # rows: actual, cols: predicted
        tn, fp, fn, tp = cm.ravel()
        names.append(name)
        accs.append(accuracy_score(y_te, y_pred))
        fars.append(fp / max(tn + fp, 1) * 100)
        frrs.append(fn / max(fn + tp, 1) * 100)
        cms.append(cm)

    s = args.suffix
    plot_accuracy(names, accs, Path("results") / f"accuracy_comparison{s}.png")
    plot_far_frr(names, fars, frrs, Path("results") / f"far_frr_comparison{s}.png")
    plot_confusion_matrices(names, cms, Path("results") / f"confusion_matrices{s}.png")


if __name__ == "__main__":
    main()
