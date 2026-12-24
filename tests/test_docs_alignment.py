"""Docs, saved reports, and code share the same cut-offs and quality gates."""
from __future__ import annotations

import json

from src.config import (
    MIN_CALL_DURATION_SEC,
    MIN_CALL_SNR_DB,
    MIN_CALL_VOICED,
    MIN_DURATION_SEC,
    MIN_SNR_DB,
    MIN_VOICED_FRACTION,
    ROOT,
)
from src.features.audio import MIN_DURATION_SEC as AUDIO_MIN_DURATION
from src.features.audio import MIN_SNR_DB as AUDIO_MIN_SNR
from src.features.audio import MIN_VOICED_FRACTION as AUDIO_MIN_VOICED
from src.models.registry import load_live_audio_model
from src.predict import thresholds_for

FORBIDDEN = (
    "zkTLS",
    "zktls",
    "Primus",
    "blockchain",
    "0.35 / 0.65",
    "0.35/0.65",
)


def test_quality_gates_are_shared() -> None:
    assert MIN_DURATION_SEC == AUDIO_MIN_DURATION == 1.0
    assert MIN_VOICED_FRACTION == AUDIO_MIN_VOICED == 0.15
    assert MIN_SNR_DB == AUDIO_MIN_SNR == 5.0
    assert MIN_CALL_DURATION_SEC == 4.0
    assert MIN_CALL_SNR_DB == 10.0
    assert MIN_CALL_VOICED == 0.35
    live = load_live_audio_model()
    gates = live.get("quality_gates") or {}
    assert gates["min_duration_sec"] == MIN_DURATION_SEC
    assert gates["min_voiced_fraction"] == MIN_VOICED_FRACTION
    assert gates["min_snr_db"] == MIN_SNR_DB


def test_live_thresholds_match_saved_report() -> None:
    report = json.loads((ROOT / "reports" / "live_audio_metrics.json").read_text(encoding="utf-8"))
    pack = load_live_audio_model()
    thr = thresholds_for(pack)
    saved = report["models"]["svm_rbf"]["thresholds"]
    assert pack["model_name"] == "svm_rbf"
    assert abs(thr["hc_high"] - 0.4335) < 1e-9
    assert abs(thr["pd_high"] - 0.6912) < 1e-9
    assert saved["hc_high"] == pack["decision_thresholds"]["hc_high"]
    assert saved["pd_high"] == pack["decision_thresholds"]["pd_high"]
    metrics = report["models"]["svm_rbf"]["metrics"]
    assert abs(metrics["person_auc"] - 0.7236) < 1e-9
    assert abs(metrics["lodo_mean_person_auc"] - 0.5142) < 1e-9


def test_docs_state_live_cutoffs_and_quality_gates() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    knowledge = (ROOT / "src" / "assistant" / "knowledge.md").read_text(encoding="utf-8")
    for doc in (readme, knowledge):
        assert "0.434" in doc or "43%" in doc or "0.4335" in doc
        assert "0.691" in doc or "69%" in doc
        assert "1.0" in doc or "1 s" in doc or "1 second" in doc
        assert "0.15" in doc
        assert "5.0" in doc or "5 dB" in doc
        assert "4.0" in doc or "4 s" in doc or "4 seconds" in doc
        assert "10.0" in doc or "10 dB" in doc
        assert "0.35" in doc


def test_repo_has_no_stale_setup_or_identity_claims() -> None:
    skip = {".git", ".venv", "venv", "__pycache__"}
    texts = []
    for path in ROOT.rglob("*"):
        if any(part in skip for part in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".md", ".txt", ".json", ".yml", ".toml", ".example"}:
            continue
        if path.name == "test_docs_alignment.py":
            continue
        texts.append((path, path.read_text(encoding="utf-8", errors="ignore")))
    for path, text in texts:
        lowered = text.lower()
        for token in FORBIDDEN:
            assert token.lower() not in lowered, f"{path} contains {token}"
        if path.name in {"README.md", "knowledge.md"}:
            assert ".env" not in text
            assert "0.35 / 0.65" not in text
