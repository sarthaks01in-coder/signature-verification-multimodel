"""HOG features + pair-based dataset. Each pair (a, b) → |feat_a - feat_b|, label 1=same author / 0=different."""
import re
from pathlib import Path

import numpy as np
from skimage.feature import hog
from tqdm import tqdm

from preprocess import preprocess

# Filename pattern produced by normalize_dataset.py / combine_datasets.py
NAME_RE = re.compile(r"^(original|forgeries)_(\d{3})_(\d{2})\.png$")


def extract_hog(image):
    """Extract HOG features from a preprocessed (150, 220) float32 image."""
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(10, 10),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def pair_features(a, b):
    """Rich pair-comparison vector — must match what generate_pairs() builds.

    Concatenates: |a-b|, (a-b)^2, a*b, plus L2-distance and cosine-similarity scalars.
    Returned as float32 to keep peak memory manageable on the rich (~32k-dim) vector.
    """
    diff = a - b
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
    scalars = np.array([np.linalg.norm(diff), np.dot(a, b) / denom])
    return np.concatenate([np.abs(diff), diff ** 2, a * b, scalars]).astype(np.float32)


def load_signatures(data_dir):
    """Walk full_org/ + full_forg/ and group HOG vectors by user.

    Returns: dict {user_id: {'genuine': [feat, ...], 'forged': [feat, ...]}}
    """
    root = Path(data_dir)
    users: dict[int, dict[str, list]] = {}
    folders = [(root / "full_org",  "genuine"),
               (root / "full_forg", "forged")]
    files = [(f, kind) for folder, kind in folders if folder.exists()
             for f in sorted(folder.iterdir()) if f.is_file()]

    for f, kind in tqdm(files, desc=f"HOG {root.name}", unit="img"):
        m = NAME_RE.match(f.name)
        if not m:
            continue
        uid = int(m.group(2))
        feat = extract_hog(preprocess(str(f)))
        users.setdefault(uid, {"genuine": [], "forged": []})[kind].append(feat)
    return users


def generate_pairs(users, n_per_user=50, seed=42):
    """Build balanced positive (same-author) and negative (different) pairs.

    Per user: n_per_user/2 positives + n_per_user/2 negatives.
    Negatives split ~50/50 into:
      Type A — genuine + skilled forgery of THIS user (hard case)
      Type B — genuine of THIS user + genuine of a DIFFERENT user (easy case)
    """
    rng = np.random.RandomState(seed)
    n_pos = n_per_user // 2
    n_neg = n_per_user - n_pos
    n_neg_a = n_neg // 2
    n_neg_b = n_neg - n_neg_a

    user_ids = sorted(users.keys())
    X, y, pair_users, pair_kinds = [], [], [], []

    def add(feat, label, ua, ub, kind):
        X.append(feat); y.append(label)
        pair_users.append((ua, ub)); pair_kinds.append(kind)

    for uid in tqdm(user_ids, desc="generating pairs", unit="user"):
        gen  = users[uid]["genuine"]
        forg = users[uid]["forged"]
        others = [u for u in user_ids if u != uid]

        # --- Positive pairs: two distinct genuines of the same user ---
        if len(gen) >= 2:
            for _ in range(n_pos):
                i, j = rng.choice(len(gen), size=2, replace=False)
                add(pair_features(gen[i], gen[j]), 1, uid, uid, "pos_same_genuine")

        # --- Negative type A: same-user genuine vs skilled forgery ---
        if gen and forg:
            for _ in range(n_neg_a):
                i = rng.randint(len(gen)); j = rng.randint(len(forg))
                add(pair_features(gen[i], forg[j]), 0, uid, uid, "neg_skilled_forgery")

        # --- Negative type B: genuine of this user vs genuine of another ---
        if gen and others:
            for _ in range(n_neg_b):
                other = others[rng.randint(len(others))]
                other_gen = users[other]["genuine"]
                if not other_gen: continue
                i = rng.randint(len(gen)); j = rng.randint(len(other_gen))
                add(pair_features(gen[i], other_gen[j]), 0, uid, other, "neg_different_user")

    return np.array(X), np.array(y), pair_users, pair_kinds


def build_pair_dataset(data_dir, n_per_user=50, seed=42):
    """Convenience: load signatures + generate pairs. Returns (X, y, pair_users, pair_kinds)."""
    users = load_signatures(data_dir)
    return generate_pairs(users, n_per_user=n_per_user, seed=seed)


def split_users(user_ids, test_fraction=0.2, seed=42):
    """Disjoint train/test user split. Returns (train_set, test_set)."""
    rng = np.random.default_rng(seed)
    unique = sorted(set(int(u) for u in user_ids))
    n_test = max(1, int(round(len(unique) * test_fraction)))
    test = set(rng.choice(unique, size=n_test, replace=False).tolist())
    train = set(unique) - test
    return train, test


def filter_pairs_by_users(X, y, pair_users, allowed_users):
    """Keep only pairs where BOTH users are in allowed_users.

    Drops cross-set pairs (one train user + one test user) so train and test
    truly cover disjoint signers.
    """
    allowed = set(int(u) for u in allowed_users)
    mask = np.array([(int(a) in allowed) and (int(b) in allowed)
                     for a, b in pair_users])
    return X[mask], y[mask], [pu for pu, keep in zip(pair_users, mask) if keep]


if __name__ == "__main__":
    print("Building pair dataset from data/combined/ ...")
    X, y, pu, kinds = build_pair_dataset("data/combined")
    expected = {"pos_same_genuine": 1, "neg_skilled_forgery": 0, "neg_different_user": 0}

    # 1. Distribution
    from collections import Counter
    counts = Counter(kinds)
    print(f"\nTotal pairs: {len(y)}  feature shape: {X.shape}")
    for k in expected:
        print(f"  {k:<22} {counts[k]}")
    assert sum(counts.values()) == len(y), "kind counts don't sum to total"

    # 2. Label/kind consistency
    label_mismatches = [(i, kinds[i], int(y[i])) for i in range(len(y))
                        if expected[kinds[i]] != y[i]]
    if not label_mismatches:
        print("✅ All labels consistent with kinds")
    else:
        print(f"❌ Label mismatches: {len(label_mismatches)}  e.g. {label_mismatches[:3]}")

    # 3. User-id sanity vs kind
    uid_mismatches = []
    for i, k in enumerate(kinds):
        a, b = pu[i]
        same = (a == b)
        if k in ("pos_same_genuine", "neg_skilled_forgery") and not same:
            uid_mismatches.append((i, k, a, b))
        if k == "neg_different_user" and same:
            uid_mismatches.append((i, k, a, b))
    if not uid_mismatches:
        print("✅ All user IDs consistent with kinds")
    else:
        print(f"❌ User-id mismatches: {len(uid_mismatches)}  e.g. {uid_mismatches[:3]}")

    # 4. Examples per kind
    print("\nExamples (5 per kind):")
    desc = {
        "pos_same_genuine":    lambda a, b: f"POS same-genuine: user {a:03d} ↔ user {b:03d}, label=1",
        "neg_skilled_forgery": lambda a, b: f"NEG skilled-forgery: user {a:03d} (genuine) ↔ user {b:03d} (forgery), label=0",
        "neg_different_user":  lambda a, b: f"NEG different-user: user {a:03d} (genuine) ↔ user {b:03d} (genuine), label=0",
    }
    for k in expected:
        idxs = [i for i, kk in enumerate(kinds) if kk == k][:5]
        print(f"  --- {k} ---")
        for i in idxs:
            print(f"    {desc[k](*pu[i])}")

    # 5. Verdict
    print()
    if not label_mismatches and not uid_mismatches:
        print("✅ PAIR GENERATION CORRECT — ready for training")
    else:
        print("❌ BUG FOUND — see issues above")
