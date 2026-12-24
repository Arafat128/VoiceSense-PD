"""Detailed PD / non-PD explanations for a single prediction.

The primary local attribution is SHAP: TreeExplainer for Random Forest and
XGBoost, and a background-summarized KernelExplainer for SVM-RBF and MLP.
Z-scores, class-mean distance, and global feature importance stay in the
returned payload so existing UI and tests keep working. If SHAP cannot run,
the explanation falls back to those earlier scores.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import DISCLAIMER, feature_meaning

TREE_MODELS = {"random_forest", "xgboost"}
KERNEL_MODELS = {"svm_rbf", "mlp", "logreg"}
KERNEL_BACKGROUND = 12
KERNEL_NSAMPLES = 64
SHAP_BACKGROUND_ROWS = 40


def explain_prediction(
    model_pack: dict[str, Any],
    feature_row: pd.Series,
    proba_pd: float,
    pred_label: int,
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Build a detailed explanation using:
    - model probability
    - SHAP per-sample attributions when they can be computed
    - RF / tree global feature importance ranking
    - distance of each value to PD vs HC training class means
    - clinical glossary text
    """
    feature_names: list[str] = model_pack["feature_names"]
    importances = model_pack.get("feature_importances") or []
    means = model_pack.get("train_means") or {}
    stds = model_pack.get("train_stds") or {}
    class_means = model_pack.get("class_means") or {}
    pd_means = class_means.get("PD") or {}
    hc_means = class_means.get("HC") or {}

    imp_map = {item["feature"]: float(item["importance"]) for item in importances}
    shap_block = _shap_attributions(model_pack, feature_row, feature_names)
    shap_map = shap_block.get("values") or {}

    local_scores = []
    for feat in feature_names:
        val = float(feature_row[feat])
        mu = float(means.get(feat, np.nan)) if means.get(feat) is not None else np.nan
        sd = float(stds.get(feat, np.nan)) if stds.get(feat) is not None else np.nan
        z = 0.0 if (sd == 0 or np.isnan(sd)) else (val - mu) / sd
        importance = float(imp_map.get(feat, 0.0))

        mu_pd = pd_means.get(feat)
        mu_hc = hc_means.get(feat)
        supports_pd: bool | None = None
        dist_pd = dist_hc = None
        if mu_pd is not None and mu_hc is not None:
            dist_pd = abs(val - float(mu_pd))
            dist_hc = abs(val - float(mu_hc))
            if dist_pd < dist_hc:
                supports_pd = True
            elif dist_hc < dist_pd:
                supports_pd = False
            else:
                supports_pd = None

        class_sep = 0.0
        if dist_pd is not None and dist_hc is not None:
            class_sep = abs(dist_hc - dist_pd)
        fallback_local = (importance * (abs(z) + class_sep)) if importance else (abs(z) + class_sep)

        shap_value = shap_map.get(feat)
        if shap_value is not None:
            local = abs(float(shap_value))
            if shap_value > 0:
                supports_pd = True
            elif shap_value < 0:
                supports_pd = False
        else:
            local = fallback_local

        local_scores.append(
            {
                "feature": feat,
                "local_score": float(local),
                "value": val,
                "train_mean": None if np.isnan(mu) else float(mu),
                "pd_mean": None if mu_pd is None else float(mu_pd),
                "hc_mean": None if mu_hc is None else float(mu_hc),
                "z_score": float(z),
                "model_importance": importance,
                "supports_pd": supports_pd,
                "dist_to_pd_mean": None if dist_pd is None else float(dist_pd),
                "dist_to_hc_mean": None if dist_hc is None else float(dist_hc),
                "shap_value": None if shap_value is None else float(shap_value),
            }
        )

    local_scores.sort(key=lambda t: t["local_score"], reverse=True)
    top = local_scores[:top_k]

    why_pd: list[dict[str, Any]] = []
    why_not: list[dict[str, Any]] = []

    for item in top:
        feat = item["feature"]
        entry = {
            **item,
            "meaning": feature_meaning(feat),
            "comparison": _comparison_text(item),
            "supports": (
                "PD"
                if item["supports_pd"] is True
                else "Healthy / non-PD"
                if item["supports_pd"] is False
                else "neutral / unclear"
            ),
        }
        if item["supports_pd"] is True:
            why_pd.append(entry)
        elif item["supports_pd"] is False:
            why_not.append(entry)
        else:
            if pred_label == 1:
                why_pd.append(entry)
            else:
                why_not.append(entry)

    if pred_label == -1:
        decision = "Uncertain (between the model's cut-offs)"
        confidence = max(proba_pd, 1.0 - proba_pd)
    else:
        decision = "PD" if pred_label == 1 else "Healthy Control (not PD)"
        confidence = proba_pd if pred_label == 1 else (1.0 - proba_pd)

    n_pd = sum(1 for t in top if t["supports_pd"] is True)
    n_hc = sum(1 for t in top if t["supports_pd"] is False)
    used_shap = bool(shap_block.get("ok"))

    summary_lines = [
        f"Screening decision: {decision}",
        f"Model probability of PD: {proba_pd:.1%}",
        f"Confidence in decision: {confidence:.1%}",
        f"Dataset/model language: {model_pack.get('language', 'n/a')} ({model_pack.get('display_name', '')})",
        f"Classifier: {model_pack.get('model_name', 'n/a')}",
    ]
    if used_shap:
        summary_lines.append(
            f"SHAP ({shap_block.get('explainer')}): among the top {top_k} features, "
            f"{n_pd} push toward PD and {n_hc} push toward healthy / non-PD."
        )
    else:
        summary_lines.append(
            f"Among the top {top_k} influential features: "
            f"{n_pd} closer to PD training profile, {n_hc} closer to healthy training profile."
        )
        if shap_block.get("fallback_reason"):
            summary_lines.append(
                "SHAP attributions were unavailable for this model, so the ranking uses "
                "training-profile distance and global feature importance."
            )

    if pred_label == -1:
        summary_lines.append(
            "Overall: the score falls between the model's PD and healthy cut-offs, "
            "so no side is called."
        )
    elif pred_label == 1:
        summary_lines.append(
            "Overall: the classifier scores this sample toward PD because its acoustic pattern "
            "is nearer the PD training profile on important dysphonia/spectral cues "
            "(e.g., pitch/loudness instability, noise, reduced harmonic quality, or MFCC shifts)."
        )
    else:
        summary_lines.append(
            "Overall: the classifier scores this sample toward healthy control because its acoustic "
            "pattern is nearer the healthy training profile on important cues "
            "(more stable phonation/loudness and/or healthier harmonic/spectral pattern)."
        )

    top_shap = [
        {
            "feature": t["feature"],
            "shap_value": t["shap_value"],
            "abs_shap": None if t["shap_value"] is None else abs(float(t["shap_value"])),
            "value": t["value"],
            "supports": (
                "PD"
                if t["supports_pd"] is True
                else "Healthy"
                if t["supports_pd"] is False
                else "neutral"
            ),
            "meaning": feature_meaning(t["feature"]),
        }
        for t in top
    ]

    return {
        "decision": decision,
        "pred_label": int(pred_label),
        "probability_pd": float(proba_pd),
        "probability_hc": float(1.0 - proba_pd),
        "confidence": float(confidence),
        "summary_lines": summary_lines,
        "why_pd": why_pd,
        "why_not_pd": why_not,
        "top_influential_features": [
            {
                "feature": t["feature"],
                "local_score": t["local_score"],
                "value": t["value"],
                "z_score": t["z_score"],
                "importance": t["model_importance"],
                "shap_value": t["shap_value"],
                "supports": (
                    "PD"
                    if t["supports_pd"] is True
                    else "Healthy"
                    if t["supports_pd"] is False
                    else "neutral"
                ),
                "pd_mean": t["pd_mean"],
                "hc_mean": t["hc_mean"],
                "meaning": feature_meaning(t["feature"]),
            }
            for t in top
        ],
        "shap": {
            "ok": used_shap,
            "explainer": shap_block.get("explainer"),
            "base_value": shap_block.get("base_value"),
            "fallback_reason": shap_block.get("fallback_reason"),
            "values": shap_map,
            "top_contributions": top_shap,
        },
        "disclaimer": DISCLAIMER,
    }


def shap_background_from_frame(frame: pd.DataFrame, max_rows: int = SHAP_BACKGROUND_ROWS) -> list[list[float]]:
    """Compact training background stored in a model pack for KernelExplainer."""
    clean = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if clean.empty:
        return []
    if len(clean) > max_rows:
        clean = clean.sample(n=max_rows, random_state=42)
    return clean.to_numpy(dtype=float).tolist()


def _comparison_text(item: dict[str, Any]) -> str:
    val = item["value"]
    parts = [f"Sample value = {val:.6g}."]
    if item.get("shap_value") is not None:
        direction = "toward PD" if item["shap_value"] > 0 else "toward healthy / non-PD"
        if item["shap_value"] == 0:
            direction = "neither side"
        parts.append(f"SHAP value = {item['shap_value']:.4g} ({direction}).")
    if item.get("pd_mean") is not None and item.get("hc_mean") is not None:
        parts.append(
            f"Training PD mean = {item['pd_mean']:.6g}; "
            f"training healthy mean = {item['hc_mean']:.6g}."
        )
        if item.get("dist_to_pd_mean") is not None and item.get("dist_to_hc_mean") is not None:
            parts.append(
                f"Distance to PD mean {item['dist_to_pd_mean']:.6g}; "
                f"distance to healthy mean {item['dist_to_hc_mean']:.6g}."
            )
    elif item.get("train_mean") is not None:
        rel = (
            "higher than"
            if val > item["train_mean"]
            else "lower than"
            if val < item["train_mean"]
            else "about equal to"
        )
        parts.append(f"It is {rel} the overall training mean ({item['train_mean']:.6g}).")
    parts.append(f"Model importance weight ≈ {item['model_importance']:.4f}; z-score ≈ {item['z_score']:.3f}.")
    return " ".join(parts)


def _shap_attributions(
    model_pack: dict[str, Any],
    feature_row: pd.Series,
    feature_names: list[str],
) -> dict[str, Any]:
    try:
        import shap  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "fallback_reason": f"shap import failed: {exc}"}

    pipe = model_pack.get("pipeline")
    if pipe is None:
        return {"ok": False, "fallback_reason": "model pack has no pipeline"}

    row = pd.DataFrame([{name: float(feature_row[name]) for name in feature_names}], columns=feature_names)
    model_name = str(model_pack.get("model_name") or "")
    try:
        if model_name in TREE_MODELS or _looks_like_tree(pipe):
            return _tree_shap(pipe, row, feature_names)
        return _kernel_shap(model_pack, pipe, row, feature_names)
    except Exception as tree_exc:  # noqa: BLE001
        try:
            kernel = _kernel_shap(model_pack, pipe, row, feature_names)
            if kernel.get("ok"):
                kernel["fallback_reason"] = f"tree explainer failed ({tree_exc}); used KernelExplainer"
                return kernel
        except Exception as kernel_exc:  # noqa: BLE001
            return {
                "ok": False,
                "fallback_reason": f"SHAP failed: {tree_exc}; kernel fallback failed: {kernel_exc}",
            }
        return {"ok": False, "fallback_reason": f"SHAP failed: {tree_exc}"}


def _looks_like_tree(pipe) -> bool:
    clf = _final_estimator(pipe)
    inners = _inner_estimators(clf)
    return bool(inners) and all(hasattr(est, "feature_importances_") for est in inners)


def _final_estimator(pipe):
    if hasattr(pipe, "named_steps") and "clf" in pipe.named_steps:
        return pipe.named_steps["clf"]
    return pipe


def _inner_estimators(clf) -> list[Any]:
    calibrated = getattr(clf, "calibrated_classifiers_", None)
    if calibrated:
        return [getattr(item, "estimator", item) for item in calibrated]
    return [clf]


def _transform_features(pipe, frame: pd.DataFrame) -> np.ndarray:
    transformed = frame
    if hasattr(pipe, "named_steps"):
        for name, step in pipe.named_steps.items():
            if name == "clf":
                break
            transformed = step.transform(transformed)
    return np.asarray(transformed, dtype=float)


def _tree_shap(pipe, row: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    import shap

    clf = _final_estimator(pipe)
    estimators = _inner_estimators(clf)
    if not estimators or not all(hasattr(est, "feature_importances_") for est in estimators):
        raise TypeError("model is not a tree ensemble")

    scaled = _transform_features(pipe, row)
    values = []
    bases = []
    for est in estimators:
        explainer = shap.TreeExplainer(est)
        raw = explainer.shap_values(scaled)
        values.append(_positive_class_row(raw))
        bases.append(_positive_base(explainer.expected_value))
    mean_values = np.mean(np.vstack(values), axis=0)
    mapping = {name: float(mean_values[i]) for i, name in enumerate(feature_names)}
    return {
        "ok": True,
        "explainer": "TreeExplainer",
        "base_value": float(np.mean(bases)) if bases else None,
        "values": mapping,
        "fallback_reason": None,
    }


def _kernel_shap(
    model_pack: dict[str, Any],
    pipe,
    row: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, Any]:
    import shap

    background = _kernel_background(model_pack, feature_names)
    if background is None or len(background) == 0:
        return {"ok": False, "fallback_reason": "no background rows for KernelExplainer"}

    def predict_pd(data: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(data, dtype=float), columns=feature_names)
        return np.asarray(pipe.predict_proba(frame)[:, 1], dtype=float)

    summarized = shap.kmeans(background, min(KERNEL_BACKGROUND, len(background)))
    explainer = shap.KernelExplainer(predict_pd, summarized)
    raw = explainer.shap_values(row.to_numpy(dtype=float), nsamples=KERNEL_NSAMPLES, silent=True)
    values = _positive_class_row(raw)
    mapping = {name: float(values[i]) for i, name in enumerate(feature_names)}
    return {
        "ok": True,
        "explainer": "KernelExplainer",
        "base_value": _positive_base(explainer.expected_value),
        "values": mapping,
        "fallback_reason": None,
    }


def _kernel_background(model_pack: dict[str, Any], feature_names: list[str]) -> np.ndarray | None:
    stored = model_pack.get("shap_background")
    if stored:
        arr = np.asarray(stored, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == len(feature_names):
            return arr
    means = model_pack.get("train_means") or {}
    stds = model_pack.get("train_stds") or {}
    if not means:
        return None
    rng = np.random.default_rng(42)
    rows = []
    mu = np.array([float(means.get(name, 0.0) or 0.0) for name in feature_names], dtype=float)
    sd = np.array([float(stds.get(name, 0.0) or 0.0) for name in feature_names], dtype=float)
    sd = np.where(sd <= 0, 1e-6, sd)
    rows.append(mu)
    for _ in range(SHAP_BACKGROUND_ROWS - 1):
        rows.append(mu + rng.normal(0.0, 0.35, size=len(feature_names)) * sd)
    return np.vstack(rows)


def _positive_class_row(raw: Any) -> np.ndarray:
    if isinstance(raw, list):
        chosen = raw[1] if len(raw) > 1 else raw[0]
        arr = np.asarray(chosen, dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[-1] > 1 else arr[:, :, 0]
    if arr.ndim == 2:
        arr = arr[0]
    return np.asarray(arr, dtype=float).reshape(-1)


def _positive_base(expected: Any) -> float:
    if isinstance(expected, (list, tuple, np.ndarray)):
        arr = np.asarray(expected, dtype=float).reshape(-1)
        if arr.size > 1:
            return float(arr[1])
        return float(arr[0])
    return float(expected)
