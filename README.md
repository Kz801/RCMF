# RCMF

Code for **RCMF: Reliability-Driven Correlated Multimodal Fusion with Strictly Proper Scoring for Calibrated Depression Assessment**.

RCMF is a single-stage probabilistic multimodal fusion framework built around a shared working error covariance matrix. It integrates empirical Bayes-anchored unimodal risk and precision estimation, correlation-aware constrained minimum-variance weighting with inverse-uncertainty turn pooling, and a unit-slope variance-matched readout trained under a strictly proper cumulative binary log-score.

## Repository Structure

```text
RCMF/
├── daic_woz/
│   ├── preprocess_text.py
│   ├── preprocess_audio.py
│   ├── preprocess_visual.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── e_daic/
│   ├── preprocess_text.py
│   ├── preprocess_audio.py
│   ├── preprocess_visual.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── cmdc/
│   ├── preprocess_text.py
│   ├── preprocess_audio.py
│   ├── preprocess_visual.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── d_vlog/
│   ├── preprocess_audio.py
│   ├── preprocess_visual.py
│   ├── preprocess_visual_geom.py
│   ├── preprocess_turns.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── baselines/
│   ├── __init__.py
│   ├── models.py
│   ├── rev_models.py
│   └── train_baselines.py
├── conformal/
│   └── run_cv_conformal.py
├── requirements.txt
└── .gitignore
```

## Environment

Tested with Python 3.10+, PyTorch 2.x, and CUDA GPUs.

```bash
pip install -r requirements.txt
```

## Data Preparation

The four benchmark datasets are not redistributed here and must be obtained directly from their original authors:

- **DAIC-WOZ** (AVEC 2017): English clinical interviews, PHQ-8 regression (`[0, 24]`), official split `107 / 35 / 47`.
- **E-DAIC** (AVEC 2019): Extended English clinical interviews, PHQ-8 regression (`[0, 24]`), official split `163 / 56 / 56`.
- **CMDC**: Chinese clinical interviews, PHQ-9 regression (`[0, 27]`) and MDD screening, official 5-fold cross-validation (`5FoldSplitInfo.xlsx`).
- **D-Vlog**: Audio-visual naturalistic vlogs, binary classification, official split `647 / 102 / 212`.

Place the raw corpora under `./raw_data/`:

```text
raw_data/
├── DAIC-WOZ/
├── E-DAIC/
│   └── labels/
├── CMDC/
└── D-Vlog/
```

Alternatively, pass `--data_root` / `--split_csv_dir` via the command line or edit the path constants at the top of each script.

## Feature Extraction

Run the extractors in order for each dataset. Clinical cohorts use frozen `BAAI/bge-m3` text embeddings, `microsoft/wavlm-large` audio features (layer-averaged), and 84-D camera-origin-invariant OpenFace kinematics (`AU` 60-D, `Pose` 12-D, `Gaze` 12-D). D-Vlog uses official 25-D acoustic and 136-D 2D facial landmark sequences aggregated per segment (`[mean, std]`).

```bash
# DAIC-WOZ
python daic_woz/preprocess_text.py
python daic_woz/preprocess_audio.py
python daic_woz/preprocess_visual.py

# E-DAIC
python e_daic/preprocess_text.py
python e_daic/preprocess_audio.py
python e_daic/preprocess_visual.py

# CMDC
python cmdc/preprocess_text.py
python cmdc/preprocess_audio.py
python cmdc/preprocess_visual.py

# D-Vlog
python d_vlog/preprocess_audio.py
python d_vlog/preprocess_visual.py
python d_vlog/preprocess_turns.py
```

Extracted turn-level caches are saved under `./data/<dataset>/pt_cache_turns_clean/`.

## Training and Evaluation

Each dataset script can be run directly from the command line or an IDE. All experiments use five fixed training seeds `{42, 1024, 2024, 3407, 7777}`.

```bash
python daic_woz/train.py
python e_daic/train.py
python cmdc/train.py
python d_vlog/train.py
```

Default paths write logs, predictions, and checkpoints to `./outputs/<dataset>/`.

## Baselines and Post-Hoc Conformal Prediction

Matched-protocol baselines (Ridge, Concat-MLP, Late-Softmax, MulT-Attn, Deep-Ens(5), MC-Drop(30)) and cross-conformal wrappers are implemented in `baselines/` and `conformal/`:

```bash
python baselines/train_baselines.py --help
python conformal/run_cv_conformal.py --help
```

## Contact

For questions regarding the code, please open an issue on GitHub or contact the corresponding author (Xinke Li, `lixinke@cqmu.edu.cn`).
