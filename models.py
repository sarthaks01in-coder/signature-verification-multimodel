"""Unified model registry for the multi-model comparison."""
import re

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_models():
    """Returns a dict of {model_name: untrained_model_instance}."""
    return {
        # Linear baseline — fits a weighted line separating genuine vs forged in feature space.
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        # Non-linear margin classifier — projects features into a higher-dim space using an RBF kernel.
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale",
            class_weight="balanced", probability=True, random_state=42,
        ),
        # Ensemble of decision trees — each tree votes; reduces overfit by averaging.
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=20,
            class_weight="balanced", n_jobs=-1, random_state=42,
        ),
        # Gradient-boosted trees — each new tree corrects errors of the previous, usually best on tabular data.
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42,
        ),
    }


def name_to_filename(model_name: str) -> str:
    """Convert 'SVM (RBF)' → 'svm_rbf.pkl'. Lowercase, underscores, no special chars."""
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_") + ".pkl"


if __name__ == "__main__":
    models = get_models()
    print(f"{'Model':<22} {'Filename':<22} Class")
    print("-" * 70)
    for name, model in models.items():
        print(f"{name:<22} {name_to_filename(name):<22} {type(model).__name__}")
