from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

CODE_TOKEN_PATTERN = r"(?u)\b[a-zA-Z_]\w+\b"

DEFAULT_TEXT_VECTORIZER_KWARGS = {
    "ngram_range": (1, 2),
    "max_features": 10_000,
    "min_df": 2,
    "sublinear_tf": True,
    "stop_words": "english",
}

DEFAULT_CODE_VECTORIZER_KWARGS = {
    "ngram_range": (1, 2),
    "max_features": 5_000,
    "min_df": 2,
    "sublinear_tf": True,
    "token_pattern": CODE_TOKEN_PATTERN,
}

CONTINUOUS_FEATURES = [
    "difficulty",
    "formula_count",
    "desc_word_count",
    "time_limit",
    "memory_limit_mb",
    "input_spec_word_count",
    "output_spec_word_count",
    "notes_word_count",
]

BINARY_FEATURES = [
    "has_difficulty",
    "has_notes",
]

CATEGORICAL_FEATURES = [
    "input_shape",
    "input_content",
    "output_shape",
    "output_content",
]


# ------------------------------ #
# --- MAIN FUNCTION ------------ #
# ------------------------------ #


def build_preprocessor(
    text_vectorizer_kwargs: dict = DEFAULT_TEXT_VECTORIZER_KWARGS,
    code_vectorizer_kwargs: dict = DEFAULT_CODE_VECTORIZER_KWARGS,
) -> Pipeline:
    """Return an unfitted preprocessing pipeline."""
    text_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(**text_vectorizer_kwargs)),
        ("svd", TruncatedSVD(n_components=100, random_state=42)),
        ("norm", Normalizer()),
    ])
    code_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(**code_vectorizer_kwargs)),
        ("svd", TruncatedSVD(n_components=50, random_state=42)),
        ("norm", Normalizer()),
    ])
    categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    continuous_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    column_transformer = ColumnTransformer([
        ("text", text_pipeline, "combined_text"),
        ("code", code_pipeline, "source_code"),
        ("categorical", categorical_encoder, CATEGORICAL_FEATURES),
        ("continuous", continuous_pipeline, CONTINUOUS_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ])
    return Pipeline([("preprocessor", column_transformer)])
