from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

# Paths
PATH_DATA = Path("./data")
PATH_ENGINEERED_DATA = PATH_DATA / "engineered"
PATH_SPLIT_DATA = PATH_DATA / "split"

# Split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Saving kwargs
JSONL_KWARGS = {"orient": "records", "lines": True, "date_format": "iso"}


# ------------------------------ #
# --- MAIN FUNCTION ------------ #
# ------------------------------ #


def split_data(
    X: pd.DataFrame,
    y: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified multilabel train/test split that preserves tag prevalence in both sets.

    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.DataFrame): Binary label matrix.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]: X_train, X_test, y_train, y_test.
    """
    msss = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(msss.split(X, y))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    return X_train, X_test, y_train, y_test


# ------------------------------ #
# --- ENTRY POINT -------------- #
# ------------------------------ #


if __name__ == "__main__":
    X = pd.read_json(PATH_ENGINEERED_DATA / "X.jsonl", lines=True)
    y = pd.read_json(PATH_ENGINEERED_DATA / "y.jsonl", lines=True)

    X_train, X_test, y_train, y_test = split_data(X, y)

    PATH_SPLIT_DATA.mkdir(parents=True, exist_ok=True)
    X_train.to_json(PATH_SPLIT_DATA / "X_train.jsonl", **JSONL_KWARGS)
    X_test.to_json(PATH_SPLIT_DATA / "X_test.jsonl", **JSONL_KWARGS)
    y_train.to_json(PATH_SPLIT_DATA / "y_train.jsonl", **JSONL_KWARGS)
    y_test.to_json(PATH_SPLIT_DATA / "y_test.jsonl", **JSONL_KWARGS)
