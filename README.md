# CAS-Text: Detecting HWT / LGT / HLT via Complex-Adaptive-System Features

Author: YANG Cailian

Submission for the AIGC Trust Detection challenge (Task 1, phase 2).

We treat each text as a complex adaptive system and measure the emergent
statistical signatures that differ between human-written (HWT), LLM-generated
(LGT) and LLM-refined (HLT) text: Zipf/Heaps scaling laws, DFA long-range
correlations, multifractal spectrum width, rare-word burstiness/memory,
entropy and compression complexity, and word co-occurrence network topology.
A histogram-gradient-boosted tree trained on these 31 features, evaluated with
group-aware cross-validation, produces the submitted `prediction.json`.

## Repository layout

```
src/features.py        # 31-dim language-agnostic CAS feature battery
src/extract.py         # parallel extraction over train.json -> out/features.csv
src/analyze.py         # effect sizes, JS divergence, PCA, HLT positioning
src/train_model.py     # GroupKFold CV (HistGBDT + LogisticRegression)
src/predict.py         # fit final models, predict test set -> prediction.json
src/make_report.py     # render technical_report.pdf from out/ artifacts
prediction.json        # submission file (testp2)
technical_report.pdf   # method, training, inference, reproduction
github_url.txt         # URL of this repository
```

## Official datasets

Download the official datasets from the task's GitHub Releases (do not redistribute):

- `train.json` — https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json
- `testp1.json` — https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase1-v1/testp1.json
- `testp2.json` — https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json

Place them next to the repository or adjust paths in `src/predict.py` / `src/extract.py`.

## Setup

```bash
# Python 3.12 recommended
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the official datasets from the competition page and place them at:

- `train.json`   (19,200 paired triplets: human_written_text / llm_generated_text / llm_refined_text)
- `testp2.json`  (1,000 unlabelled texts)

## Reproduction

```bash
python src/extract.py --workers 8          # ~110 min on 8 cores -> out/features.csv
python src/analyze.py                      # out/feature_report.csv + figures
python src/train_model.py                  # group-aware CV -> out/cv_results.json
python src/predict.py --test testp2.json   # ~8 min -> prediction.json
python src/make_report.py                  # -> technical_report.pdf
```

All models use only the official training data. Inference is strictly
one-text-per-prediction; no test-set statistics or external information are
used (see technical_report.pdf, Section 8).
