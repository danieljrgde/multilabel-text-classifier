import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV

# from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from tqdm import tqdm

from scripts.preprocess import build_preprocessor

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

# Paths
PATH_DATA = Path("./data")
PATH_SPLIT_DATA = PATH_DATA / "split"
PATH_MODELS = Path("./models")

# Target tags
TARGET_TAGS = [
    "math",
    "graphs",
    "strings",
    "number theory",
    "trees",
    "geometry",
    "games",
    "probabilities",
]

# Training
N_ITER_SEARCH = 20
RANDOM_STATE = 42
CV_SEARCH = 3
CV_THRESHOLD = 5

# Hyperparameter search space
PARAM_DISTRIBUTIONS = {
    "preprocessor__preprocessor__text__tfidf__ngram_range": [(1, 1), (1, 2)],
    "preprocessor__preprocessor__text__tfidf__max_features": [10_000, 20_000, 30_000],
    "preprocessor__preprocessor__text__svd__n_components": [100, 200, 300],
    "preprocessor__preprocessor__code__tfidf__ngram_range": [(1, 1), (1, 2)],
    "preprocessor__preprocessor__code__tfidf__max_features": [2_000, 5_000, 10_000],
    "preprocessor__preprocessor__code__svd__n_components": [50, 100, 150],
    "classifier__estimator__estimator__C": [0.01, 0.1, 1.0, 10.0],
}

# CLASSIFIER = OneVsRestClassifier(
#     LogisticRegression(
#         C=1.0,
#         class_weight="balanced",
#         max_iter=200,
#         solver="liblinear",
#     )
# )
CLASSIFIER = OneVsRestClassifier(
    CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", max_iter=2000),
        cv=3,
    )
)


# ------------------------------ #
# --- AUXILIARY FUNCTIONS ------ #
# ------------------------------ #


def build_pipeline() -> Pipeline:
    """Combine the preprocessor and classifier into a single trainable pipeline."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", CLASSIFIER),
        ]
    )


def search_hyperparams(X_train: pd.DataFrame, y_train: np.ndarray) -> dict:
    """Random search over PARAM_DISTRIBUTIONS; returns the best param dict found."""
    cv = MultilabelStratifiedKFold(
        n_splits=CV_SEARCH, shuffle=True, random_state=RANDOM_STATE
    )
    search = RandomizedSearchCV(
        build_pipeline(),
        PARAM_DISTRIBUTIONS,
        n_iter=N_ITER_SEARCH,
        scoring=make_scorer(f1_score, average="macro", zero_division=0),
        cv=cv,
        refit=False,
        random_state=RANDOM_STATE,
        verbose=3,
    )
    search.fit(X_train, y_train)
    return search.best_params_


def tune_thresholds(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict:
    """Optimize per-tag decision thresholds on OOF probabilities from k-fold CV."""
    cv = MultilabelStratifiedKFold(
        n_splits=CV_THRESHOLD, shuffle=True, random_state=RANDOM_STATE
    )

    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )

    thresholds = {}
    for tag_idx, tag_name in enumerate(tqdm(TARGET_TAGS, desc="Tuning thresholds")):
        best_thresh, best_f1 = 0.5, -np.inf
        for thresh in np.linspace(0.05, 0.95, 181):
            preds = (oof_probs[:, tag_idx] >= thresh).astype(int)
            score = f1_score(y_train[:, tag_idx], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thresh = float(thresh)
        thresholds[tag_name] = best_thresh

    return thresholds


# ------------------------------ #
# --- MAIN FUNCTION ------------ #
# ------------------------------ #


def train() -> None:
    X_train = pd.read_json(PATH_SPLIT_DATA / "X_train.jsonl", lines=True)
    y_train = pd.read_json(PATH_SPLIT_DATA / "y_train.jsonl", lines=True)[
        TARGET_TAGS
    ].values

    best_params = search_hyperparams(X_train, y_train)

    pipeline = build_pipeline()
    pipeline.set_params(**best_params)
    pipeline.fit(X_train, y_train)
    thresholds = tune_thresholds(pipeline, X_train, y_train)

    PATH_MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PATH_MODELS / "pipeline.joblib")

    with open(PATH_MODELS / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)


# ------------------------------ #
# --- ENTRY POINT -------------- #
# ------------------------------ #


if __name__ == "__main__":
    train()
