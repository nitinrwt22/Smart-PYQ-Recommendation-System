"""
vectorizer.py
=============
TF-IDF Vectorization Module for Smart PYQ Recommendation System
----------------------------------------------------------------
Converts cleaned question text into numerical vectors using scikit-learn's
TfidfVectorizer so that questions can be mathematically compared and ranked.

┌─────────────────────────────────────────────────────────────────┐
│  What is TF-IDF?  (Simple Explanation)                         │
│                                                                 │
│  TF-IDF = Term Frequency × Inverse Document Frequency          │
│                                                                 │
│  ① TF  (Term Frequency)                                        │
│     How often a word appears in ONE document (question).        │
│     Example: "deadlock" appears 3 times → TF is high.          │
│                                                                 │
│  ② IDF (Inverse Document Frequency)                            │
│     How rare the word is across ALL documents.                  │
│     "the" appears everywhere → IDF ≈ 0  (common, unimportant)  │
│     "deadlock" is rare      → IDF high  (specific, important)  │
│                                                                 │
│  ③ TF-IDF = TF × IDF                                           │
│     High score = word is frequent in THIS question BUT rare     │
│     across the dataset → it's a distinctive keyword.           │
│                                                                 │
│  Real Example:                                                  │
│    Q: "Explain the Banker's Algorithm for deadlock avoidance."  │
│    → "banker"   : high TF-IDF (very specific to this topic)    │
│    → "deadlock" : medium TF-IDF (used in a few questions)      │
│    → "explain"  : low TF-IDF (appears in almost every Q)       │
└─────────────────────────────────────────────────────────────────┘

Pipeline
--------
    Raw questions
        │
        ▼  (preprocessing.py)
    Cleaned text  e.g. "explain banker algorithm deadlock avoidance"
        │
        ▼  (vectorizer.py — this module)
    TF-IDF matrix  shape: (n_questions × n_unique_terms)
        │
        ▼  (recommendation.py — next step)
    Cosine similarity → ranked recommendations

Usage
-----
    from src.vectorizer import build_tfidf_matrix, transform_query

    # 1. Fit on dataset and get feature matrix
    tfidf_matrix, vectorizer = build_tfidf_matrix(df, column="cleaned_question")

    # 2. Transform a new query question
    query_vec = transform_query("binary search tree", vectorizer)
"""

import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Default vectorizer hyper-parameters (tuned for short exam questions)
# ---------------------------------------------------------------------------
_DEFAULT_PARAMS: dict = {
    # min_df: ignore terms that appear in fewer than N documents.
    #   → removes extremely rare/misspelt words that add noise.
    "min_df": 1,

    # max_df: ignore terms that appear in more than X% of documents.
    #   → 0.90 means: drop any word present in >90% of questions
    #      (those words are too common to be discriminative).
    "max_df": 0.90,

    # ngram_range: consider both single words AND two-word phrases.
    #   → (1, 2) captures "binary search" as one feature instead of
    #     treating "binary" and "search" as independent features.
    "ngram_range": (1, 2),

    # sublinear_tf: apply log(1 + TF) instead of raw TF.
    #   → prevents a word that appears 10× from scoring 10× more than
    #     a word that appears 1×. Keeps scores balanced.
    "sublinear_tf": True,

    # analyzer: tokenize by word (not character n-grams).
    "analyzer": "word",
}


# ---------------------------------------------------------------------------
# Core public functions
# ---------------------------------------------------------------------------

def build_tfidf_matrix(
    df: pd.DataFrame,
    column: str = "cleaned_question",
    vectorizer_params: Optional[dict] = None,
) -> tuple[spmatrix, TfidfVectorizer]:
    """
    Fit a TfidfVectorizer on a DataFrame column and return the feature matrix.

    This function:
        1. Validates the input column.
        2. Drops any empty/NaN rows (they would corrupt the matrix).
        3. Fits the vectorizer on the full corpus (all questions).
        4. Transforms the corpus to a sparse TF-IDF matrix.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the cleaned question text.
    column : str
        Column name holding cleaned text (default: "cleaned_question").
    vectorizer_params : dict | None
        Optional overrides for TfidfVectorizer keyword arguments.
        Merged with ``_DEFAULT_PARAMS``; caller values take priority.

    Returns
    -------
    tfidf_matrix : scipy.sparse.csr_matrix
        Shape (n_docs, n_features).  Each row = one question vector.
    vectorizer : TfidfVectorizer
        Fitted vectorizer.  Use ``.transform()`` on new questions.

    Raises
    ------
    ValueError
        If the specified column is not found in the DataFrame.
    ValueError
        If the column contains no valid (non-empty) text after cleaning.

    Example
    -------
    >>> tfidf_matrix, vectorizer = build_tfidf_matrix(df, column="cleaned_question")
    >>> print(tfidf_matrix.shape)          # (60, 312) — 60 questions, 312 unique terms
    >>> print(type(tfidf_matrix))          # <class 'scipy.sparse.csr.csr_matrix'>
    """
    # ── Validate column ─────────────────────────────────────────────────────
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in DataFrame.\n"
            f"Available columns: {list(df.columns)}\n"
            "Tip: Run preprocess_dataframe() first to create 'cleaned_question'."
        )

    # ── Extract corpus; drop empty strings / NaN ────────────────────────────
    corpus: pd.Series = df[column].fillna("").astype(str)
    valid_mask = corpus.str.strip().str.len() > 0
    if not valid_mask.any():
        raise ValueError(
            f"Column '{column}' contains no usable text. "
            "Run preprocessing before vectorization."
        )

    corpus_clean = corpus[valid_mask].tolist()

    # ── Build vectorizer with merged params ─────────────────────────────────
    params = {**_DEFAULT_PARAMS, **(vectorizer_params or {})}
    vectorizer = TfidfVectorizer(**params)

    # ── Fit + transform in one pass (efficient: single scan of corpus) ───────
    tfidf_matrix: spmatrix = vectorizer.fit_transform(corpus_clean)

    return tfidf_matrix, vectorizer


def transform_query(
    query: str,
    vectorizer: TfidfVectorizer,
) -> spmatrix:
    """
    Convert a single cleaned query string into a TF-IDF vector.

    The query MUST be preprocessed (via ``clean_text``) before calling
    this function — the same way the training corpus was prepared.

    Parameters
    ----------
    query : str
        Cleaned question string (output of ``preprocessing.clean_text``).
    vectorizer : TfidfVectorizer
        A **fitted** TfidfVectorizer (returned by ``build_tfidf_matrix``).

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape (1, n_features). Row vector for the query.

    Example
    -------
    >>> from src.preprocessing import clean_text
    >>> raw = "What is a binary search tree?"
    >>> query_cleaned = clean_text(raw)
    >>> query_vec = transform_query(query_cleaned, vectorizer)
    >>> print(query_vec.shape)   # (1, 312)
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string. "
            "Make sure to run clean_text() on the raw question first."
        )

    # .transform() uses vocabulary learnt during .fit_transform() — no re-fitting.
    return vectorizer.transform([query])


def get_feature_names(vectorizer: TfidfVectorizer) -> list[str]:
    """
    Return the list of all feature (term) names learnt by the vectorizer.

    Useful for inspecting which n-grams were extracted from the corpus.

    Parameters
    ----------
    vectorizer : TfidfVectorizer
        A fitted TfidfVectorizer.

    Returns
    -------
    list[str]
        Sorted list of term strings corresponding to matrix columns.
    """
    return vectorizer.get_feature_names_out().tolist()


def get_top_terms(
    tfidf_matrix: spmatrix,
    vectorizer: TfidfVectorizer,
    row_idx: int,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """
    Return the top-N terms with highest TF-IDF scores for a given question.

    Parameters
    ----------
    tfidf_matrix : spmatrix
        Full TF-IDF matrix from ``build_tfidf_matrix``.
    vectorizer : TfidfVectorizer
        Fitted vectorizer.
    row_idx : int
        Index of the question row in the matrix.
    top_n : int
        Number of top terms to return (default: 10).

    Returns
    -------
    list[tuple[str, float]]
        List of (term, score) pairs, sorted by descending TF-IDF score.

    Example
    -------
    >>> top = get_top_terms(tfidf_matrix, vectorizer, row_idx=0, top_n=5)
    >>> for term, score in top:
    ...     print(f"  {term:25s}  {score:.4f}")
    """
    feature_names = get_feature_names(vectorizer)
    row_array = np.asarray(tfidf_matrix[row_idx].todense()).flatten()
    top_indices = row_array.argsort()[::-1][:top_n]
    return [(feature_names[i], float(row_array[i])) for i in top_indices if row_array[i] > 0]


# ---------------------------------------------------------------------------
# Persistence helpers  (save / load vectorizer between sessions)
# ---------------------------------------------------------------------------

def save_vectorizer(vectorizer: TfidfVectorizer, path: str) -> None:
    """
    Persist a fitted TfidfVectorizer to disk using pickle.

    Parameters
    ----------
    vectorizer : TfidfVectorizer
        Fitted vectorizer to save.
    path : str
        File path for the pickle file (e.g. "models/tfidf_vectorizer.pkl").
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"✅ Vectorizer saved → {path}")


def load_vectorizer(path: str) -> TfidfVectorizer:
    """
    Load a previously saved TfidfVectorizer from disk.

    Parameters
    ----------
    path : str
        File path of the saved pickle file.

    Returns
    -------
    TfidfVectorizer
        The deserialised, ready-to-use vectorizer.

    Raises
    ------
    FileNotFoundError
        If no file exists at the given path.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved vectorizer found at '{path}'.\n"
            "Run build_tfidf_matrix() and save_vectorizer() first."
        )
    with open(path, "rb") as f:
        vectorizer = pickle.load(f)
    print(f"✅ Vectorizer loaded ← {path}")
    return vectorizer


# ---------------------------------------------------------------------------
# Standalone demo  —  run:  python src/vectorizer.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from src.preprocessing import clean_text, preprocess_dataframe

    print("=" * 65)
    print("  Smart PYQ — TF-IDF Vectorization Demo")
    print("=" * 65)

    # ── 1. Load and preprocess dataset ──────────────────────────────────────
    csv_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "dataset", "btech_cse_pyqs.csv")
    )
    if not os.path.exists(csv_path):
        print(f"⚠️  Dataset not found at: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df["cleaned_question"] = preprocess_dataframe(df, column="question")
    print(f"\n📂 Dataset loaded: {len(df)} questions from {csv_path}")

    # ── 2. Build TF-IDF matrix ───────────────────────────────────────────────
    print("\n🔢 Building TF-IDF matrix …")
    tfidf_matrix, vectorizer = build_tfidf_matrix(df, column="cleaned_question")

    vocab_size = len(get_feature_names(vectorizer))
    print(f"\n   Matrix shape  : {tfidf_matrix.shape}")
    print(f"   Rows          : {tfidf_matrix.shape[0]}  (one per question)")
    print(f"   Columns       : {tfidf_matrix.shape[1]}  (unique n-gram features)")
    print(f"   Vocabulary    : {vocab_size} terms")
    print(f"   Sparsity      : "
          f"{100 * (1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])):.1f}%"
          " (most cells are 0 — sparse matrix saves memory)")

    # ── 3. Show top terms per question ───────────────────────────────────────
    print("\n📌 Top TF-IDF terms for first 5 questions:\n")
    for i in range(min(5, len(df))):
        raw_q  = df["question"].iloc[i]
        top    = get_top_terms(tfidf_matrix, vectorizer, row_idx=i, top_n=5)
        print(f"  Q{i+1}: {raw_q}")
        print(f"  Cleaned : {df['cleaned_question'].iloc[i]}")
        print(f"  Top terms: ", end="")
        print(", ".join(f"'{t}' ({s:.3f})" for t, s in top))
        print()

    # ── 4. Transform a brand-new query question ──────────────────────────────
    print("─" * 65)
    print("🔍 Transforming a new unseen query:\n")

    raw_query    = "How does binary search work on a sorted array?"
    clean_query  = clean_text(raw_query)
    query_vector = transform_query(clean_query, vectorizer)

    print(f"  Raw query    : {raw_query}")
    print(f"  Cleaned      : {clean_query}")
    print(f"  Vector shape : {query_vector.shape}")
    print(f"  Non-zero dims: {query_vector.nnz}  (only matched terms score > 0)")

    # Show which features scored > 0
    feature_names = get_feature_names(vectorizer)
    nz_indices    = query_vector.nonzero()[1]
    print(f"  Matched terms: ", end="")
    matched = [(feature_names[i], float(query_vector[0, i])) for i in nz_indices]
    matched.sort(key=lambda x: -x[1])
    print(", ".join(f"'{t}' ({s:.3f})" for t, s in matched))

    # ── 5. Save vectorizer for reuse ────────────────────────────────────────
    print("\n" + "─" * 65)
    model_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "models", "tfidf_vectorizer.pkl")
    )
    save_vectorizer(vectorizer, model_path)

    # Reload and verify it still works
    loaded_vec   = load_vectorizer(model_path)
    reloaded_vec = transform_query(clean_query, loaded_vec)
    print(f"   Reload check : shape={reloaded_vec.shape}, nnz={reloaded_vec.nnz}  ✔")

    print("\n" + "=" * 65)
    print("  Vectorization complete.")
    print("  Import build_tfidf_matrix() and transform_query() in")
    print("  recommendation.py to compute cosine similarity scores.")
    print("=" * 65)
