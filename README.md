# Signature Verification — Multi-Model Comparison

Offline handwritten signature verification using HOG features and four classical ML classifiers, trained on a combined CEDAR + department-collected dataset.

## Dataset

We combine two sources to broaden signer diversity:

- **CEDAR**: 55 users × 24 signatures × 2 (genuine + forged) = 2,640 images
- **Department-collected**: 14 usable users (after cleanup) × ~10 signatures × 2 = 277 images
- **Combined total**: 69 unique signers, **2,917 signatures** (1,459 genuine + 1,458 forged)

Getting the department data into a trainable shape required real cleanup:

- **HEIC support** — iPhone signatures (`.heic`) decoded via `pillow-heif`, then re-encoded as PNG.
- **Typo handling** — filenames like `Orignal_156_*.jpg` (missing 'i') were rescued, recovering 20 files for 2 students.
- **Stray-extension repair** — files like `original_192_1jpg.jpg` were salvaged.
- **ID collision avoidance** — CEDAR keeps IDs `001–055`; department IDs are offset by `+100` (`104–292`), guaranteeing no overlap when datasets merge.
- **Student pruning** — students with too few samples or missing genuine/forged pairs were removed (validated by `validate_dataset.py`).

A read-only backup of the raw department zips lives at `data/department_raw/` (chmoded `a-w`).

## Models Compared

| Model | One-line description |
|---|---|
| Logistic Regression | simple linear baseline — fits a class-weighted linear boundary |
| SVM (RBF) | non-linear margin classifier via the kernel trick |
| Random Forest | ensemble of decision trees, votes averaged |
| XGBoost | gradient boosting — usually the strongest performer on tabular features |

All four are wrapped in `models.py` with identical, reproducible random seeds. Features are HOG (`orientations=9`, `pixels_per_cell=(10,10)`, `cells_per_block=(2,2)`, L2-Hys block norm) → 10,584-dim vectors per 150×220 image.

The train/test split is **by user, not by sample** (`features.train_test_split_by_user`), so the test set contains signers the model never saw during training — an honest evaluation of generalization.

## How to run

1. `pip install -r requirements.txt`  *(macOS XGBoost users also need `brew install libomp`)*
2. Place CEDAR in `data/cedar/` and department zips in `data/department_raw/` (then run `normalize_dataset.py`)
3. `python combine_datasets.py`
4. `python validate_dataset.py --data data/combined`  *(should print ✅ READY FOR TRAINING)*
5. `python train.py --data data/combined`  *(~10–15 min — fits all 4 models, writes `results/comparison_table.csv`)*
6. `python evaluate.py`  *(generates 3 comparison plots in `results/`)*
7. `streamlit run app.py`  *(interactive verifier with model picker)*

To repeat the same flow on a single dataset:

```bash
python train.py --data data/cedar      --output-suffix _cedar
python train.py --data data/department --output-suffix _dept
```

## Results

Held-out test set: 14 unseen signers / 1,125 pair predictions, after StandardScaler on rich pair features (|a−b|, (a−b)², a·b, plus L2 distance and cosine similarity).

<!-- BEGIN: results/comparison_table.md -->
| Model               |   Accuracy |   Precision |   Recall |     F1 |   FAR (%) |   FRR (%) |   Train Time (s) |
|:--------------------|-----------:|------------:|---------:|-------:|----------:|----------:|-----------------:|
| Logistic Regression |     0.6044 |      0.7742 |   0.5143 | 0.6180 |   24.7059 |   48.5714 |           3.0171 |
| SVM (RBF)           |     0.6533 |      0.8004 |   0.5900 | 0.6793 |   24.2353 |   41.0000 |        1226.6740 |
| Random Forest       |     0.6311 |      0.7714 |   0.5786 | 0.6612 |   28.2353 |   42.1429 |           4.8390 |
| XGBoost             |     0.6160 |      0.7769 |   0.5371 | 0.6351 |   25.4118 |   46.2857 |         357.7150 |
<!-- END: results/comparison_table.md -->

🏆 **SVM (RBF) wins both** accuracy (0.6533) and FAR (24.24%). The signature-verification trade-off matters: at this point ~1 in 4 forgeries still slip through, so this is a useful first-pass screen but not a standalone decision.

Three diagnostic plots also land in `results/`:

- `accuracy_comparison.png` — horizontal bar chart, models sorted best-first
- `far_frr_comparison.png` — FAR vs FRR side-by-side per model (lower is better; for signature verification, **FAR** matters most — it's the rate at which forgeries fool the system)
- `confusion_matrices.png` — 2×2 grid of per-model confusion matrices

## Project Structure

```
IS_PBL/
├── data/
│   ├── department_raw/     read-only backup of original zips
│   ├── department/         normalized department signatures (full_org/, full_forg/)
│   ├── cedar/              CEDAR signatures (full_org/, full_forg/)
│   └── combined/           merged dataset used for training
├── models/                 trained classifiers (*.pkl, joblib)
├── results/                comparison table + plots
├── normalize_dataset.py    raw → normalized PNGs (HEIC, typos, double-ext)
├── combine_datasets.py     CEDAR + department → combined/ with ID remapping
├── validate_dataset.py     pre-training sanity checks (--data root)
├── preprocess.py           per-image: grayscale → Otsu → crop → resize → float32
├── features.py             HOG extraction + user-level train/test split
├── models.py               unified registry of the 4 classifiers
├── train.py                fit all 4, evaluate, write comparison table
├── evaluate.py             generate the 3 comparison plots
├── verify.py               CLI: pair-based — `python verify.py <query> <reference> [--all]`
├── app.py                  Streamlit UI: upload query + reference, model picker, compare-all panel
├── requirements.txt
└── README.md
```

## Why FAR matters more than FRR

In signature verification:
- **FAR** (False Acceptance Rate) — a forgery accepted as genuine. Direct fraud risk.
- **FRR** (False Rejection Rate) — a genuine signature rejected. Inconvenience, recoverable.

Most banks tune systems for low FAR even at the cost of higher FRR. The `compute_metrics()` helper in `train.py` reports both so the comparison table makes the trade-off explicit.
