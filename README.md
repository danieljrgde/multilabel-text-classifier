# Multilabel Text Classifier

Multi-label classification of competitive programming problems (subset of CodeForces dataset) into topic tags.

## Problem

Each problem comes as a raw JSON file containing its description, input/output specification, sample cases, source code, difficulty rating, and resource limits. The goal is to predict which of 8 topic tags apply: `math`, `graphs`, `strings`, `number theory`, `trees`, `geometry`, `games`, `probabilities`. A problem can carry multiple tags simultaneously, making this a multi-label task with significant class imbalance (math and graphs dominate; probabilities and games are rare).

## Data

The dataset is not included in this repository. The problems come from [Codeforces](https://codeforces.com/), and the record format resembles that of [xCodeEval](https://github.com/ntunlp/xCodeEval); check their terms before redistributing any of it.

To run the pipeline, place one JSON file per sample in `data/raw/`, named `sample_<id>.json`, with these fields:

- **Text:** `prob_desc_description`, `prob_desc_input_spec`, `prob_desc_output_spec`, `prob_desc_notes`
- **Samples:** `prob_desc_sample_inputs`, `prob_desc_sample_outputs`
- **Metadata:** `difficulty`, `prob_desc_time_limit`, `prob_desc_memory_limit`
- **Code:** `source_code`
- **Labels:** `tags` (list of strings)

The results below were obtained on the original dataset, so other data will give different numbers.

## Approach

Features are extracted from three sources: the problem text (description + specs + notes), the source code, and structured metadata (difficulty, time limit, memory limit, I/O format). Text and code are each vectorized with TF-IDF and compressed with TruncatedSVD; categorical and numeric features are encoded and scaled separately. A `OneVsRestClassifier` wrapping a calibrated `LinearSVC` is trained on the combined feature matrix. Hyperparameters are tuned with `RandomizedSearchCV`, and per-tag decision thresholds are optimized on out-of-fold probabilities from a 5-fold cross-validation to maximize tag-level F1.

## Results

| Metric | Train | Test |
|---|---|---|
| Macro-F1 | 0.793 | 0.670 |
| Micro-F1 | 0.726 | 0.641 |
| Weighted-F1 | 0.727 | 0.643 |

Per-tag test F1 (sorted by performance):

| Tag | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| games | 0.762 | 0.762 | 0.762 | 0.840 |
| trees | 0.694 | 0.769 | 0.730 | 0.805 |
| geometry | 0.800 | 0.606 | 0.690 | 0.721 |
| strings | 0.696 | 0.655 | 0.675 | 0.687 |
| probabilities | 0.733 | 0.611 | 0.667 | 0.564 |
| (none) | 0.719 | 0.619 | 0.665 | 0.755 |
| graphs | 0.580 | 0.741 | 0.650 | 0.600 |
| math | 0.538 | 0.706 | 0.610 | 0.640 |
| number theory | 0.544 | 0.614 | 0.577 | 0.611 |

Text features dominate (47-60% of classifier weight per tag), followed by code features (27-39%). `math` and `number theory` are the hardest tags because they share most of their vocabulary and co-occur heavily. `probabilities` is bottlenecked by scarce training examples (74 positives).

## Pipeline

| Script | Description |
|---|---|
| `scripts/ingest.py` | Concurrently loads all per-sample `.json` files and merges them into a single `ingested.jsonl` |
| `notebooks/eda.ipynb` | Exploratory analysis of distributions, label co-occurrence, and feature correlations |
| `scripts/feature_engineering.py` | Extracts text features (word counts, formula count, combined text), structural features (I/O shape and content type), and metadata; builds the binary label matrix |
| `scripts/preprocess.py` | Defines the sklearn preprocessing pipeline: TF-IDF + SVD for text and code, OHE for categoricals, imputation + scaling for numerics |
| `scripts/split.py` | 80/20 train/test split using `MultilabelStratifiedShuffleSplit` to preserve per-tag prevalence |
| `scripts/train.py` | Runs `RandomizedSearchCV` for hyperparameter search, fits the final pipeline, tunes per-tag thresholds via OOF cross-validation, and saves `pipeline.joblib` + `thresholds.json` |
| `notebooks/evaluation.ipynb` | Evaluates the saved model: per-tag metrics, probability distributions, PR curves, and feature importance |
| `scripts/predict.py` | Loads the saved model and returns predicted tags for a single raw `.json` file |

## Usage

```bash
# 1. Ingest raw samples
python -m scripts.ingest

# 2. Engineer features and build label matrix
python -m scripts.feature_engineering

# 3. Split into train/test
python -m scripts.split

# 4. Train and save model
python -m scripts.train

# 5. Predict tags for a single sample
python -m scripts.predict <sample_id>
```
