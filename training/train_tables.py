"""
Train the English (UCI parkinsons.data) feature-table models.

BenSParX (Bengali) is trained by training/train_bangla.py with person-grouped CV.

Protocol (same leak-safe recipe as the live vowel model):
- Subject-grouped stratified 5-fold CV, repeated
- StandardScaler / imputer fit on the training fold only
- Random Forest, RBF-SVM, XGBoost, and MLP
- Sigmoid probability calibration on subject-grouped folds
- Decision cut-offs from out-of-fold 10th / 90th quantiles (hc_high, pd_high)
- 95% CIs from a subject bootstrap of the out-of-fold predictions

A subject-balanced 80/20 hold-out is still written for Feature lab demo rows.
Headline metrics come from the grouped CV, not from that small hold-out.

Offline only. Pass the dataset root with --data-dir or VOICESENSE_DATA_DIR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.explain import shap_background_from_frame
from training.common import (
    DISCLAIMER,
    MODELS_DIR,
    REPORTS_DIR,
    resolve_data_dir,
    stratified_group_holdout,
)
from training.data_loading import load_dataset
from training.evaluate import (
    _binary_metrics,
    bootstrap_ci,
    derive_thresholds,
    fit_final,
    repeated_grouped_oof,
)

DATASET_KEY = "english_uci"
MODEL_NAMES = ("random_forest", "svm_rbf", "xgboost", "mlp")
PROTOCOL = (
    "subject-grouped stratified 5-fold CV, repeated {repeats}x; "
    "95% CI = 1000x subject bootstrap; sigmoid calibration; "
    "hc_high / pd_high from out-of-fold 10th/90th quantiles"
)


def flat_metrics(ci: dict, protocol: str) -> dict:
    out: dict[str, Any] = {"protocol": protocol}
    for level in ("clip", "person"):
        for key in ("auc", "balanced_accuracy", "sensitivity", "specificity"):
            out[f"{level}_{key}"] = ci[level][key]["value"]
            out[f"{level}_{key}_ci95"] = ci[level][key]["ci95"]
        out[f"{level}_n"] = ci[level]["n"]
        out[f"{level}_brier"] = ci[level]["brier"]
    return out


def importances_of(pipe, features: list[str]) -> list[dict]:
    clf = pipe.named_steps["clf"]
    inner = [
        c.estimator
        for c in getattr(clf, "calibrated_classifiers_", [])
        if hasattr(c.estimator, "feature_importances_")
    ]
    if hasattr(clf, "feature_importances_"):
        inner = [clf]
    if not inner:
        return []
    imp = np.mean([c.feature_importances_ for c in inner], axis=0)
    return [{"feature": features[i], "importance": float(imp[i])} for i in np.argsort(imp)[::-1]]


def _table_from_bundle(data) -> pd.DataFrame:
    table = data.X.copy()
    table.insert(0, "clip_id", data.sample_ids)
    table.insert(1, "variant", "clean")
    table.insert(2, "dataset", DATASET_KEY)
    table.insert(3, "label", data.y)
    table.insert(4, "subject", data.groups)
    return table


def train_one(dataset_key: str, data_dir: Path, *, repeats: int = 5, save: bool = True) -> dict[str, Any]:
    if dataset_key != DATASET_KEY:
        raise KeyError(f"train_tables trains {DATASET_KEY}; use train_bangla for BenSParX")
    data = load_dataset(dataset_key, data_dir)
    features = list(data.feature_names)
    table = _table_from_bundle(data)
    y = table["label"].to_numpy(int)
    groups = table["subject"].to_numpy()

    train_idx, test_idx = stratified_group_holdout(y, groups)
    leak = set(groups[train_idx]).intersection(set(groups[test_idx]))
    if leak:
        raise RuntimeError(f"Subject leakage detected for {dataset_key}: {sorted(leak)[:10]}")

    protocol = PROTOCOL.format(repeats=repeats)
    blocks: dict[str, Any] = {}
    for name in MODEL_NAMES:
        print(f"{name}: {repeats}x subject-grouped 5-fold CV")
        oof = repeated_grouped_oof(table, features, name, repeats=repeats, log=print)
        clean = oof.clips
        blocks[name] = {
            "cv": bootstrap_ci(clean),
            "repeat_person_auc": [round(m["person"]["auc"], 4) for m in oof.per_repeat],
            "repeat_clip_auc": [round(m["clip"]["auc"], 4) for m in oof.per_repeat],
            "thresholds": derive_thresholds(clean),
        }
        blocks[name]["metrics"] = flat_metrics(blocks[name]["cv"], protocol)
        m = blocks[name]["metrics"]
        print(
            f"  {name}: person AUC {m['person_auc']:.3f} {m['person_auc_ci95']}  "
            f"clip AUC {m['clip_auc']:.3f} {m['clip_auc_ci95']}"
        )

    default = max(MODEL_NAMES, key=lambda n: blocks[n]["metrics"]["person_auc"])
    train = table.iloc[train_idx]
    test = table.iloc[test_idx]
    results: dict[str, Any] = {
        "dataset_key": dataset_key,
        "display_name": data.display_name,
        "language": data.language,
        "n_samples": len(table),
        "n_features": len(features),
        "n_subjects": int(table["subject"].nunique()),
        "class_counts": {"PD": int((y == 1).sum()), "HC": int((y == 0).sum())},
        "validation_protocol": protocol,
        "split": {
            "method": "subject-balanced group holdout 80/20 for Feature lab demo rows; headline metrics are subject-grouped CV",
            "train_samples": len(train),
            "test_samples": len(test),
            "train_subjects": int(train["subject"].nunique()),
            "test_subjects": int(test["subject"].nunique()),
        },
        "models": {},
        "disclaimer": DISCLAIMER,
        "feature_names": features,
        "app_default_model": default,
        "best_model": default,
        "default_model_rule": "highest subject-grouped person AUC",
    }

    rf_importances: list[dict] = []
    for name in MODEL_NAMES:
        block = blocks[name]
        pipe = fit_final(name, train, features)
        proba = pipe.predict_proba(test[features])[:, 1]
        hold = _binary_metrics(test["label"].to_numpy(int), proba)
        thr = {k: block["thresholds"][k] for k in ("pd_high", "hc_high")}
        metrics = {
            **block["metrics"],
            "holdout_auc": round(hold["auc"], 4),
            "holdout_balanced_accuracy": round(hold["balanced_accuracy"], 4),
            "holdout_brier": round(hold["brier"], 4),
        }
        importances = importances_of(pipe, features)
        if name == "random_forest":
            rf_importances = importances
        if not importances:
            importances = rf_importances
        results["models"][name] = {
            "metrics": metrics,
            "thresholds": block["thresholds"],
            "cv": block["cv"],
            "repeat_person_auc": block["repeat_person_auc"],
            "repeat_clip_auc": block["repeat_clip_auc"],
            "top_features": importances[:15],
            "artifact": f"models/{dataset_key}__{name}.joblib",
        }
        if save:
            X = train[features]
            yt = train["label"].to_numpy(int)
            joblib.dump(
                {
                    "pipeline": pipe,
                    "feature_names": features,
                    "dataset_key": dataset_key,
                    "model_name": name,
                    "language": data.language,
                    "display_name": data.display_name,
                    "positive_name": data.positive_name,
                    "negative_name": data.negative_name,
                    "feature_importances": importances,
                    "train_medians": X.median().to_dict(),
                    "train_means": X.mean().to_dict(),
                    "train_stds": X.std(ddof=0).to_dict(),
                    "class_means": {
                        "PD": X[yt == 1].mean().to_dict(),
                        "HC": X[yt == 0].mean().to_dict(),
                    },
                    "class_stds": {
                        "PD": X[yt == 1].std(ddof=0).to_dict(),
                        "HC": X[yt == 0].std(ddof=0).to_dict(),
                    },
                    "shap_background": shap_background_from_frame(X),
                    "metrics": metrics,
                    "decision_thresholds": thr,
                    "threshold_method": block["thresholds"]["method"],
                    "input_type": "feature_table",
                    "disclaimer": DISCLAIMER,
                },
                MODELS_DIR / f"{dataset_key}__{name}.joblib",
                compress=3,
            )
        print(f"  shipped {name}: holdout AUC {hold['auc']:.3f}, cut-offs {thr}")

    if save:
        hold_df = test[features].copy()
        hold_df.insert(0, "sample_id", test["clip_id"].to_numpy())
        hold_df.insert(1, "subject_id", test["subject"].to_numpy())
        hold_df.insert(2, "true_label", test["label"].to_numpy(int))
        holdout_path = MODELS_DIR / f"{dataset_key}__holdout_samples.csv"
        hold_df.to_csv(holdout_path, index=False)
        results["holdout_samples_path"] = f"models/{dataset_key}__holdout_samples.csv"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{dataset_key}__metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved report: {report_path}")
    return results


def train_all(data_dir: Path | None = None, *, repeats: int = 5) -> dict[str, Any]:
    root = Path(data_dir) if data_dir is not None else resolve_data_dir()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {DATASET_KEY: train_one(DATASET_KEY, root, repeats=repeats)}
    bensparx = root.joinpath("02_BenSParX", "BenSParX-main", "BenSParX.csv")
    if bensparx.exists():
        from training.train_bangla import train_bangla

        print("BenSParX table found: training person-grouped RF / SVM / XGBoost / MLP.")
        summary["bengali_bensparx"] = train_bangla(root, repeats=repeats, save=True)
    else:
        print("BenSParX: run `python -m training.train_bangla` (person-grouped CV).")
    _write_summary(summary)
    print(DISCLAIMER)
    return summary


def _write_summary(summary: dict[str, Any]) -> None:
    summary_path = REPORTS_DIR / "training_summary.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    compact = {k: v for k, v in previous.items() if k not in summary}
    for key, block in summary.items():
        compact[key] = {
            "display_name": block["display_name"],
            "best_model": block["best_model"],
            "app_default_model": block["app_default_model"],
            "split": block["split"],
            "models": {mn: md["metrics"] for mn, md in block["models"].items()},
        }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, indent=2)
    print(f"\nAll done. Summary: {summary_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train the UCI feature-table models (and BenSParX when that table is present)."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Dataset root. Overrides VOICESENSE_DATA_DIR.",
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    train_all(resolve_data_dir(args.data_dir), repeats=args.repeats)


if __name__ == "__main__":
    main()
