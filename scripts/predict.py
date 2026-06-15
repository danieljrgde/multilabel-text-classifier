import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from scripts.feature_engineering import TARGET_TAGS, engineer_features

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

# Paths
PATH_DATA = Path("./data")
PATH_RAW_DATA = PATH_DATA / "raw"
PATH_MODELS = Path("./models")


# ------------------------------ #
# --- AUXILIARY FUNCTIONS ------ #
# ------------------------------ #


def _load_model() -> tuple:
    """Load the trained pipeline and per-tag decision thresholds from disk."""
    pipeline = joblib.load(PATH_MODELS / "pipeline.joblib")
    with open(PATH_MODELS / "thresholds.json") as f:
        thresholds = json.load(f)
    return pipeline, thresholds


def _load_sample(path_sample: Path) -> pd.DataFrame:
    """Read a single raw JSON sample into a one-row DataFrame."""
    series = pd.read_json(path_sample, typ="series")
    df = series.to_frame().T
    df.insert(0, "sample_id", path_sample.stem)
    return df.reset_index(drop=True)


# ------------------------------ #
# --- MAIN FUNCTION ------------ #
# ------------------------------ #


def predict(path_sample: Path) -> list[str]:
    """Return the predicted tags for a single raw sample JSON file."""
    sample = _load_sample(path_sample)
    pipeline, thresholds = _load_model()

    X = engineer_features(sample)
    proba = pipeline.predict_proba(X)

    return [tag for i, tag in enumerate(TARGET_TAGS) if proba[0, i] >= thresholds[tag]]


# ------------------------------ #
# --- ENTRY POINT -------------- #
# ------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sample_id", type=int)
    args = parser.parse_args()

    path = PATH_RAW_DATA / f"sample_{args.sample_id}.json"
    print(predict(path))
