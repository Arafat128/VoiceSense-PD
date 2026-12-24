"""Shipped tabular models include XGBoost and MLP with calibrated cut-offs."""
from __future__ import annotations

import json

from src.config import ROOT
from src.models.registry import load_holdout_samples, load_model
from src.predict import predict_from_features, table_label

TABULAR = {
    "english_uci": ("random_forest", "svm_rbf", "xgboost", "mlp"),
    "bengali_bensparx": ("random_forest", "svm_rbf", "xgboost", "mlp"),
}


def test_tabular_artifacts_exist_for_all_four_families() -> None:
    for dataset_key, names in TABULAR.items():
        report = json.loads((ROOT / "reports" / f"{dataset_key}__metrics.json").read_text(encoding="utf-8"))
        for name in names:
            pack = load_model(dataset_key, name)
            assert pack["model_name"] == name
            assert pack["pipeline"] is not None
            thr = pack["decision_thresholds"]
            assert 0.05 <= float(thr["hc_high"]) < float(thr["pd_high"]) <= 0.95
            metrics = pack["metrics"]
            assert "person_auc" in metrics
            assert "person_brier" in metrics
            assert name in report["models"]
            assert report["models"][name]["artifact"] == f"models/{dataset_key}__{name}.joblib"
            row = load_holdout_samples(dataset_key).iloc[0][pack["feature_names"]]
            out = predict_from_features(dataset_key, row, name)
            assert out["pred_label"] in (-1, 0, 1)
            assert out["thresholds"] == pack["decision_thresholds"]
            assert table_label(pack, out["probability_pd"]) == out["pred_label"]
            assert out["explanation"]["shap"]["ok"] is True


def test_reports_use_repo_relative_artifact_paths() -> None:
    for path in (ROOT / "reports").glob("*__metrics.json"):
        text = path.read_text(encoding="utf-8")
        assert "models/" in text or path.name.startswith("live_")
        assert ":\\" not in text
        assert "/Users/" not in text
        assert "/home/" not in text
