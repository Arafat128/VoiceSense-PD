"""SHAP explanations run for every supported model family and keep old keys."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.explain import explain_prediction, shap_background_from_frame

OLD_KEYS = {
    "decision",
    "pred_label",
    "probability_pd",
    "probability_hc",
    "confidence",
    "summary_lines",
    "why_pd",
    "why_not_pd",
    "top_influential_features",
    "disclaimer",
}


def _toy_frame(n: int = 48, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = pd.DataFrame(
        {
            "jitter": rng.normal(0.2 + 0.4 * y, 0.08),
            "shimmer": rng.normal(0.3 + 0.3 * y, 0.08),
            "hnr": rng.normal(20.0 - 4.0 * y, 1.2),
        }
    )
    return X, y


def _pack(name: str, estimator) -> dict:
    X, y = _toy_frame()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(estimator, method="sigmoid", cv=3)),
        ]
    )
    pipe.fit(X, y)
    return {
        "pipeline": pipe,
        "feature_names": list(X.columns),
        "model_name": name,
        "language": "toy",
        "display_name": "toy",
        "feature_importances": [
            {"feature": "jitter", "importance": 0.5},
            {"feature": "shimmer", "importance": 0.3},
            {"feature": "hnr", "importance": 0.2},
        ],
        "train_means": X.mean().to_dict(),
        "train_stds": X.std(ddof=0).to_dict(),
        "class_means": {"PD": X[y == 1].mean().to_dict(), "HC": X[y == 0].mean().to_dict()},
        "shap_background": shap_background_from_frame(X),
        "_row": X.iloc[0],
        "_proba": float(pipe.predict_proba(X.iloc[[0]])[0, 1]),
    }


def _assert_explanation(pack: dict, expected_explainer: str) -> None:
    out = explain_prediction(pack, pack["_row"], pack["_proba"], 1, top_k=3)
    assert OLD_KEYS <= set(out)
    assert out["shap"]["ok"] is True
    assert out["shap"]["explainer"] == expected_explainer
    assert set(out["shap"]["values"]) == set(pack["feature_names"])
    assert out["shap"]["top_contributions"]
    assert all("shap_value" in item for item in out["top_influential_features"])
    assert any("SHAP" in line for line in out["summary_lines"])


def test_tree_explainer_random_forest() -> None:
    pack = _pack(
        "random_forest",
        RandomForestClassifier(n_estimators=40, max_depth=4, random_state=0),
    )
    _assert_explanation(pack, "TreeExplainer")


def test_tree_explainer_xgboost() -> None:
    pack = _pack(
        "xgboost",
        XGBClassifier(
            n_estimators=40,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=0,
            n_jobs=1,
        ),
    )
    _assert_explanation(pack, "TreeExplainer")


def test_kernel_explainer_svm_rbf() -> None:
    pack = _pack("svm_rbf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0))
    _assert_explanation(pack, "KernelExplainer")


def test_kernel_explainer_mlp() -> None:
    pack = _pack(
        "mlp",
        MLPClassifier(hidden_layer_sizes=(12,), max_iter=400, random_state=0),
    )
    _assert_explanation(pack, "KernelExplainer")


def test_shap_fallback_keeps_legacy_keys() -> None:
    pack = _pack(
        "random_forest",
        RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0),
    )
    pack["pipeline"] = None
    out = explain_prediction(pack, pack["_row"], 0.7, 1, top_k=3)
    assert OLD_KEYS <= set(out)
    assert out["shap"]["ok"] is False
    assert out["top_influential_features"]
