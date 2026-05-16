"""Pair-based signature verification — compare a query signature against a known reference.

Pair-based models can't classify a single image in isolation: they answer
"are these two signatures from the same author?". So verification needs:
  query     — the signature being tested
  reference — a known-genuine signature for the claimed identity
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from features import extract_hog, pair_features
from models import get_models, name_to_filename
from preprocess import preprocess

DEFAULT_MODEL = "SVM (RBF)"
LABELS = {0: "Forged/Different", 1: "Genuine (same author)"}


def _load_scaler(model_dir):
    p = Path(model_dir) / "scaler.pkl"
    return joblib.load(p) if p.exists() else None


def _build_pair_vector(query_path, reference_path, scaler):
    """Preprocess both images, extract HOG, build the rich pair vector, apply scaler."""
    q = extract_hog(preprocess(str(query_path)))
    r = extract_hog(preprocess(str(reference_path)))
    feat = pair_features(q, r).reshape(1, -1)
    if scaler is not None:
        feat = scaler.transform(feat).astype(np.float32, copy=False)
    return feat


def verify(query_path, reference_path, model_name=DEFAULT_MODEL, model_dir="models/"):
    """Returns dict: {'verdict', 'confidence', 'model_used'}.

    Confidence is the predicted class probability in [0, 1].
    """
    model_path = Path(model_dir) / name_to_filename(model_name)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run train.py first.")
    model  = joblib.load(model_path)
    scaler = _load_scaler(model_dir)

    feat = _build_pair_vector(query_path, reference_path, scaler)
    pred  = int(model.predict(feat)[0])
    proba = model.predict_proba(feat)[0]
    return {
        "verdict":    LABELS[pred],
        "confidence": float(proba[pred]),
        "model_used": model_name,
    }


def verify_all_models(query_path, reference_path, model_dir="models/"):
    """Run the (query, reference) pair through every model in the registry."""
    scaler = _load_scaler(model_dir)
    feat = _build_pair_vector(query_path, reference_path, scaler)

    out = []
    for name in get_models().keys():
        path = Path(model_dir) / name_to_filename(name)
        if not path.exists():
            continue
        model = joblib.load(path)
        pred  = int(model.predict(feat)[0])
        proba = model.predict_proba(feat)[0]
        out.append({
            "verdict":    LABELS[pred],
            "confidence": float(proba[pred]),
            "model_used": name,
        })
    return out


def main():
    ap = argparse.ArgumentParser(description="Verify a query signature against a reference.")
    ap.add_argument("query",     help="path to the signature being verified")
    ap.add_argument("reference", help="path to a known-genuine signature for the claimed identity")
    ap.add_argument("--model",     default=DEFAULT_MODEL)
    ap.add_argument("--all",       action="store_true", help="run through all 4 models")
    ap.add_argument("--model-dir", default="models/")
    args = ap.parse_args()

    if args.all:
        for r in verify_all_models(args.query, args.reference, args.model_dir):
            print(f"  {r['model_used']:<22} → {r['verdict']:<26} "
                  f"(confidence {r['confidence']:.4f})")
    else:
        r = verify(args.query, args.reference, args.model, args.model_dir)
        print(f"Query:      {args.query}")
        print(f"Reference:  {args.reference}")
        print(f"Verdict:    {r['verdict']}")
        print(f"Confidence: {r['confidence']:.4f}")
        print(f"Model used: {r['model_used']}")


if __name__ == "__main__":
    main()
