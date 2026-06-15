import json
import re
from pathlib import Path

import pandas as pd

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

# Paths
PATH_DATA = Path("./data")
PATH_INGESTED_DATA = PATH_DATA / "ingested"
PATH_ENGINEERED_DATA = PATH_DATA / "engineered"

# Saving kwargs
JSONL_KWARGS = {"orient": "records", "lines": True, "date_format": "iso"}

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


# ------------------------------ #
# --- AUXILIARY FUNCTIONS ------ #
# ------------------------------ #


def _has_alpha(tokens: list) -> bool:
    """Return True if any token contains a letter."""
    return any(re.search(r"[a-zA-Z]", tok) for tok in tokens)


def _is_yesno(lines: list) -> bool:
    """Return True if every line is YES or NO."""
    return all(line.upper() in ("YES", "NO") for line in lines)


def _has_yesno(lines: list) -> bool:
    """Return True if at least one line is YES or NO."""
    return any(line.upper() in ("YES", "NO") for line in lines)


def _is_binary(tokens: list) -> bool:
    """Return True if every token is 0 or 1."""
    return all(tok in ("0", "1") for tok in tokens)


def _is_integer(tokens: list) -> bool:
    """Return True if every token is an integer."""
    return all(re.fullmatch(r"-?\d+", tok) for tok in tokens)


def _is_float(tokens: list) -> bool:
    """Return True if every token is a decimal float."""
    return all(re.fullmatch(r"-?\d+\.\d+", tok) for tok in tokens)


def _is_interactive(lines: list) -> bool:
    """Return True if any line is an interactive query/answer (starts with '? ' or '! ')."""
    return any(re.match(r"^[?!] ", line) for line in lines)


def _parse_samples(raw: str) -> list:
    """Parse a JSON-encoded list of samples, falling back to a single-element list."""
    try:
        items = json.loads(raw)
    except Exception:
        items = [raw]
    return items if isinstance(items, list) else [items]


def _classify_sample_shape(raw: str) -> str:
    """Classify structural layout of a sample: single, pairs, grid, or array."""

    def shape_of(item: str) -> str:
        lines = [ln.strip() for ln in str(item).split("\n") if ln.strip()]
        if not lines:
            return "other"
        w = [len(ln.split()) for ln in lines]
        rules = (
            ("single", len(lines) == 1 and w[0] == 1),
            ("pairs", len(lines) >= 3 and sum(i == 2 for i in w) >= len(lines) - 1),
            ("grid", len(lines) >= 2 and len(set(w)) == 1 and w[0] > 1),
        )
        return next((label for label, cond in rules if cond), "array")

    shapes = [shape_of(item) for item in _parse_samples(raw)]
    return max(set(shapes), key=shapes.count) if shapes else "other"


def _classify_sample_content(raw: str) -> str:
    """Classify token type of a sample: interactive, yes/no, mixed, string, binary, integer, float, or other."""

    def content_of(item: str) -> str:
        lines = [ln.strip() for ln in str(item).split("\n") if ln.strip()]
        tokens = [tok for ln in lines for tok in ln.split()]
        if not tokens:
            return "other"
        rules = (
            ("interactive", _is_interactive(lines)),
            ("yes/no", _is_yesno(lines)),
            ("mixed", _has_yesno(lines)),
            ("string", _has_alpha(tokens)),
            ("binary", _is_binary(tokens)),
            ("integer", _is_integer(tokens)),
            ("float", _is_float(tokens)),
        )
        return next((label for label, cond in rules if cond), "other")

    contents = [content_of(item) for item in _parse_samples(raw)]
    return max(set(contents), key=contents.count) if contents else "other"


# ------------------------------ #
# --- EXTRACTION FUNCTIONS ----- #
# ------------------------------ #


def _extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Parse structured metadata fields: difficulty, time limit, memory limit."""
    difficulty = pd.to_numeric(df["difficulty"], errors="coerce").replace(-1, pd.NA)
    return df.assign(
        difficulty=difficulty,
        has_difficulty=difficulty.notna().astype(int),
        has_notes=df["prob_desc_notes"].notna().astype(int),
        time_limit=pd.to_numeric(
            df["prob_desc_time_limit"].str.extract(r"(\d+\.?\d*)")[0],
            errors="coerce",
        ),
        memory_limit_mb=pd.to_numeric(
            df["prob_desc_memory_limit"].str.extract(r"(\d+)")[0],
            errors="coerce",
        ),
    )


def _extract_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add word counts, formula count, has_notes flag, and combined_text for TF-IDF."""
    desc = df["prob_desc_description"].fillna("")
    inp = df["prob_desc_input_spec"].fillna("")
    out = df["prob_desc_output_spec"].fillna("")
    notes = df["prob_desc_notes"].fillna("")
    return df.assign(
        combined_text=desc + " " + inp + " " + out + " " + notes,
        desc_word_count=desc.str.split().str.len(),
        input_spec_word_count=inp.str.split().str.len(),
        output_spec_word_count=out.str.split().str.len(),
        notes_word_count=notes.str.split().str.len(),
        formula_count=desc.str.count(r"\$\$\$") // 2,
    )


def _extract_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add input/output shape and content type."""
    return df.assign(
        input_shape=df["prob_desc_sample_inputs"].apply(_classify_sample_shape),
        input_content=df["prob_desc_sample_inputs"].apply(_classify_sample_content),
        output_shape=df["prob_desc_sample_outputs"].apply(_classify_sample_shape),
        output_content=df["prob_desc_sample_outputs"].apply(_classify_sample_content),
    )


# ------------------------------ #
# --- MAIN FUNCTIONS ----------- #
# ------------------------------ #


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature extraction steps and return X ready for the training pipeline.

    Args:
        df (pd.DataFrame): Parsed dataset loaded from parsed.jsonl.

    Returns:
        pd.DataFrame: Feature matrix X with columns defined in FEATURE_COLS.
    """
    return (
        df.pipe(_extract_metadata)
        .pipe(_extract_text_features)
        .pipe(_extract_structural_features)
    )


def build_label_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the binary label matrix from the tags column.

    Args:
        df (pd.DataFrame): Parsed dataset with a tags list column.

    Returns:
        pd.DataFrame: Binary label matrix with one column per target tag.
    """
    return pd.DataFrame(
        {tag: df["tags"].apply(lambda tags: int(tag in tags)) for tag in TARGET_TAGS}
    )


# ------------------------------ #
# --- ENTRY POINT -------------- #
# ------------------------------ #


if __name__ == "__main__":
    df = pd.read_json(PATH_INGESTED_DATA / "ingested.jsonl", lines=True)

    X = engineer_features(df)
    y = build_label_matrix(df)

    PATH_ENGINEERED_DATA.mkdir(parents=True, exist_ok=True)
    X.to_json(PATH_ENGINEERED_DATA / "X.jsonl", **JSONL_KWARGS)
    y.to_json(PATH_ENGINEERED_DATA / "y.jsonl", **JSONL_KWARGS)
