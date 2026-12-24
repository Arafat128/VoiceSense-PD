# VoiceSense — Parkinson’s Voice Screening

Premium research app for **voice-based Parkinson’s disease (PD) screening** with:

- **Live microphone / audio upload** (English & Bangla prompt modes)
- **On-device processing** (local Streamlit: recording discarded after analysis)
- **Feature-table lab** (UCI English + BenSParX Bengali; one row or a whole CSV)
- **Explainable outputs** (SHAP per-sample attributions, plus why PD / why not / uncertain)
- **Conservative decision policy** to reduce false PD flags on laptop mics

> **Not a medical diagnosis.** Screening support / research only.

Three model families are included. The **live** model, used when you record, is trained on sustained vowels from three public corpora (Italian Parkinson’s Voice, UAMS/Iyer, Argentina vowel /a/: 679 clips, 231 speakers). **English** is the separate UCI Parkinson’s feature-table model (195 recordings, 32 subjects) and **Bangla** is the separate BenSParX feature-table model (900 rows; see the provenance note below). Both live only in Feature lab: their columns cannot be measured validly from a microphone clip, so they are not used in live analysis. English and Bangla mode on the live screen change the on-screen prompt only.

> **Accuracy, honestly.** On new speakers from the same corpora the live model reaches person-level AUC 0.724 (95% CI 0.66–0.79). On a corpus it never saw, mean AUC is 0.514 (Italian 0.56, UAMS 0.46, Argentina 0.53), close to chance. Treat a live result as a research demo.

## Quick start

```bash
git clone https://github.com/Arafat128/VoiceSense-PD.git
cd VoiceSense-PD
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the local URL (usually `http://localhost:8501`).

Set `VOICESENSE_DEBUG=1` before that command to show the raw traceback after a failed live analysis. Without it, the page shows the error message only.

### Project assistant

The round chat bubble on every page answers only from a short project note. It does not see recordings or scores, and it is not a diagnosis.

Set `OPENAI_API_KEY` or `XAI_API_KEY` in the process environment, or in gitignored `.streamlit/secrets.toml`. Restart the app. The key stays on the server. If neither key is set, the rest of the app still runs and the chat says the assistant is not configured.

`VOICESENSE_ASSISTANT_PROVIDER` is `openai`, `xai`, or `auto` (the default). Auto uses OpenAI when `OPENAI_API_KEY` is set, and otherwise xAI when `XAI_API_KEY` is set. `VOICESENSE_ASSISTANT_MODEL` overrides the model for the provider that was selected. The defaults are `gpt-4o-mini` for OpenAI and `grok-4` for xAI.

### Tests

```bash
python -m pip install ruff pytest
python -m ruff check .
python -m pytest
```

CI on GitHub runs the same ruff and pytest commands on Python 3.13.

### Train models (if needed)

Datasets are not in this repo. Point `VOICESENSE_DATA_DIR` or `--data-dir` at the folder that contains `01_UCI_Parkinsons`, `02_BenSParX`, `03_UCI_PD_Classification` and `05_UCI_Replicated_Acoustic` (for the BenSParX provenance and cross-dataset checks), `07_Italian_PD_Voice`, `09_UAMS_Iyer_figshare` (figshare 23849127, CC BY 4.0) and `10_Argentina_vowelA_figshare` (figshare 21453867, CC BY 4.0).

```bash
python -m training.train_tables --data-dir /path/to/datasets       # English UCI RF / SVM / XGBoost / MLP; also BenSParX if that table is present
python -m training.train_bangla --data-dir /path/to/datasets       # BenSParX, person-grouped CV
python -m training.cross_dataset --data-dir /path/to/datasets      # BenSParX vs other tables
python -m training.train_audio --data-dir /path/to/datasets      # 3-corpus vowel model
python -m training.eval_external --data-dir /path/to/datasets    # held-out corpus test
python -m training.robustness --data-dir /path/to/datasets       # noise / phone / reverb
```

The feature comparison (`training/compare_features.py`, eGeMAPS and WavLM) needs `requirements-research.txt`; WavLM stays optional and the app never loads it.

`training/` is offline. The Streamlit app does not import it.

## Models

Figures below are the subject-aware numbers in `reports/`. A small hold-out is not the same claim as cross-validation.

**Live acoustic model** (`live_audio_vowel__svm_rbf.joblib`, with a random-forest second check). Sustained vowels from Italian Parkinson’s Voice (vowels only, elderly controls; 47 speakers, 495 clips), UAMS/Iyer (/a/, controls aged 50+; 58 speakers) and Argentina (/a/; 126 speakers). 34 Praat measures (jitter, shimmer, HNR, pitch, loudness; no MFCCs). Trained with noise / gain / low-pass / phone-band / reverb augmentation and sigmoid calibration; the Possible-PD and No-clear-pattern cut-offs (69% / 43%) come from validation data. Validation: speaker-grouped 5-fold CV repeated 5 times, 95% CIs from a speaker bootstrap.

| | AUC (95% CI) | balanced accuracy |
|---|---|---|
| per person, same corpora | 0.72 (0.66–0.79) | 0.66 (0.60–0.72) |
| per clip, same corpora | 0.69 (0.62–0.76) | 0.63 |
| held-out corpus: Italian | 0.56 (0.38–0.73) | |
| held-out corpus: UAMS | 0.46 (0.29–0.64) | |
| held-out corpus: Argentina | 0.53 (0.43–0.62) | |

The previous Italian-only model reported 0.97 hold-out accuracy; it was trained on reading passages against young controls and scored 0.45 AUC on UAMS and 0.41 on Argentina, so those figures are retired. eGeMAPS and WavLM features did not beat Praat on held-out corpora (`reports/feature_comparison.md`).

Live SVM cut-offs from validation data: `hc_high = 0.4335`, `pd_high = 0.6912`. Person-level Brier score 0.214. The live random-forest second check uses `hc_high = 0.4541`, `pd_high = 0.6581`.

**English UCI model** (`training/train_tables.py`). 195 recordings, 32 subjects (147 Parkinson’s, 48 healthy), 22 published dysphonia features. Used in Feature lab only. Headline numbers are subject-grouped 5-fold CV repeated 5 times, sigmoid calibration, and 10th/90th out-of-fold quantile cut-offs. Feature lab default is the RBF SVM (highest person AUC).

| model | per-row AUC (95% CI) | per-person AUC (95% CI) | person balanced accuracy | person Brier | hc_high / pd_high |
|---|---|---|---|---|---|
| random forest | 0.769 (0.61–0.91) | 0.786 (0.59–0.94) | 0.563 | 0.159 | 0.583 / 0.778 |
| RBF SVM | 0.787 (0.63–0.92) | 0.797 (0.62–0.95) | 0.500 | 0.158 | 0.598 / 0.758 |
| XGBoost | 0.749 (0.57–0.91) | 0.781 (0.58–0.97) | 0.563 | 0.156 | 0.606 / 0.797 |
| MLP | 0.685 (0.41–0.92) | 0.714 (0.42–0.97) | 0.500 | 0.163 | 0.672 / 0.808 |

**Bengali BenSParX model** (`training/train_bangla.py`). 900 rows labelled as 120 Bangla speakers (450 Parkinson’s, 450 healthy), 71 features. Used in Feature lab only. Feature lab default is XGBoost.

*Provenance.* Every public BenSParX row equals a row of the UCI Parkinson’s Disease Classification table (Sakar et al. 2019, Turkish sustained /a/) times one constant per row (1.027–1.092), with the same label; several columns are renamed (`training/bensparx_provenance.py`, `reports/bensparx_provenance.json`). Each BenSParX speaker id mixes about 7 UCI people, so the old speaker-grouped split put the same person in train and test for 94% of test rows, and its 0.938 accuracy is retired.

| persons grouped by | model | per-row AUC (95% CI) | per-person AUC (95% CI) | person Brier | hc_high / pd_high |
|---|---|---|---|---|---|
| UCI subject (shipped) | XGBoost | 0.885 (0.84–0.93) | 0.919 (0.88–0.96) | 0.106 | 0.698 / 0.861 |
| UCI subject | random forest | 0.862 (0.81–0.91) | 0.880 (0.83–0.92) | 0.121 | 0.612 / 0.848 |
| UCI subject | MLP | 0.798 (0.73–0.86) | 0.819 (0.76–0.88) | 0.149 | 0.636 / 0.828 |
| UCI subject | RBF SVM | 0.779 (0.70–0.85) | 0.787 (0.71–0.85) | 0.147 | 0.646 / 0.854 |
| published speaker id (leaky) | random forest | 0.96 (0.95–0.97) | 1.00 (1.00–1.00) | | |

Person-grouped 5-fold CV repeated 5 times, person bootstrap CIs, grouped sigmoid calibration. Cut-offs from validation data: XGBoost calls the PD side at ≥ 86% and the healthy side at ≤ 70%, Uncertain in between. Random forest per-person AUC remains 0.88 (0.83–0.92).

*Cross-dataset* (`reports/bensparx_cross_dataset.md`, shared jitter/shimmer/noise measures, standardized per table, per-person AUC): BenSParX → UCI Replicated (Spanish) 0.56–0.60, → UCI Parkinsons (English) 0.86; other tables → BenSParX 0.56–0.73. BenSParX ↔ Turkish UCI is the same people and is not a transfer test.

*Audio.* A BenSParX row cannot be rebuilt faithfully from a recording (three toolbox-only columns, unpublished settings, unknown row scale). Rebuilt rows from 679 labelled vowels scored person AUC 0.50 (`reports/bensparx_audio_check.json`), so the app has no Bengali audio path.

## Privacy (on-device screening)

Local Streamlit is the supported privacy mode:

- Audio is scored in the Python process on **your machine**.
- A successful **Analyze voice** run **discards** the recording from Streamlit widget/session memory.
- **Discard recording** drops a clip without scoring.
- Export is an optional JSON **receipt with no WAV** and no upload filename.
- Decode may use a short-lived tempfile that is deleted immediately (librosa/container support).

**Streamlit Community Cloud is not on-device.** The browser must upload audio to the host. The app shows a warning in that case.

Screening stays on the local machine: the receipt stores scores and quality numbers, with no recording attached.

## IDM popup (Error 0x80080005)

If **Internet Download Manager** shows *Cannot transfer the download to IDM*:

1. That is **not** an app crash — IDM intercepts browser media.
2. In the app, leave **Preview captured audio** **off** (default).
3. Or exclude `localhost` from IDM browser integration.

Analysis converts audio **in memory** to WAV and does not need a file download.

## Decision policy (live voice)

Hard reject (clip is not scored): duration ≥ 1.0 s, voiced fraction ≥ 0.15, SNR ≥ 5.0 dB.

| Band | Rule (live SVM) | Meaning |
|------|------------------|---------|
| Healthy / non-PD | P(PD) ≤ 0.434 (`hc_high = 0.4335`) | No clear PD pattern |
| Uncertain | middle | Not enough evidence to flag PD |
| Possible PD | P(PD) ≥ 0.691 (`pd_high = 0.6912`) | High score only — still not diagnosis |

A firm call is downgraded to Uncertain when duration < 4.0 s, SNR < 10.0 dB, voiced fraction < 0.35, feature completeness < 0.90, or the live random-forest second check disagrees.

## Where to start

1. `app/streamlit_app.py` — the website frame (it does not score audio)
2. `app/pages/live.py` — record, upload, analyze
3. `src/__init__.py` — map of the engine, one line per file

## Project layout

```
app/streamlit_app.py     # start the site; picks one screen
app/pages/               # live, feature, privacy, about
app/assistant_ui.py      # floating project chat
app/widgets.py           # shared result cards and flash notices
app/styles.css           # visual design
app/styles.py            # loads that CSS
src/predict.py           # score a row or a recording
src/models/registry.py   # load all 11 joblib artifacts and both holdout tables
src/features/audio.py    # Praat / librosa features
src/explain.py           # technical "why", with SHAP attributions
src/plain_language.py    # everyday sentences
src/privacy.py           # receipt with no WAV
src/assistant/           # grounded Grok chat; knowledge.md is the only source
src/config.py            # constants and the feature glossary
training/                # offline only; not imported by the app
models/                  # trained files; do not edit by hand
reports/                 # metrics written by training
tests/                   # pytest
```

## Deploy notes

| Target | Status |
|--------|--------|
| **Local Streamlit** | Full app (recommended) |
| **Streamlit Community Cloud** | Possible if system audio libs available (`packages.txt` installs libsndfile) |
| **Vercel** | Not used — the ML stack is not serverless-friendly |

## Citation / data

Uses public corpora: UCI Parkinsons, BenSParX, and, for live-audio training, Italian Parkinson’s Voice, UAMS/Iyer et al. 2023 (figshare 23849127) and the Argentine vowel /a/ set (figshare 21453867). Cite original dataset authors in academic work.

## License

Research / educational use. Provide proper dataset citations. Not for clinical deployment without regulatory validation.
