"""
preprocessing.py
=================
Text Preprocessing Module for Smart PYQ Recommendation System
--------------------------------------------------------------
This module cleans and normalizes raw exam question text so it can be
compared, vectorized, and used in NLP tasks like recommendation and
classification.

Pipeline (in order):
    1. Lowercase conversion      – makes comparison case-insensitive
    2. Punctuation removal       – strips symbols that add no semantic value
    3. Tokenization              – splits sentence into individual word tokens
    4. Stopword removal          – drops very common words (the, is, a …)
    5. Lemmatization (optional)  – reduces words to their dictionary root form

Usage:
    from src.preprocessing import clean_text, preprocess_dataframe

    # Single question
    cleaned = clean_text("What is a Binary Search Tree (BST)?")
    # → "binary search tree bst"

    # Whole DataFrame column
    import pandas as pd
    df = pd.read_csv("dataset/btech_cse_pyqs.csv")
    df["cleaned_question"] = preprocess_dataframe(df, column="question")
"""

import re
import string

import nltk
import pandas as pd

# ---------------------------------------------------------------------------
# One-time NLTK resource downloads
# These are downloaded to ~/nltk_data and cached for future runs.
#
# macOS SSL fix: Python on macOS sometimes cannot verify HTTPS certificates
# for nltk.org. The block below temporarily uses an unverified SSL context
# only during the download step.
# ---------------------------------------------------------------------------
import ssl as _ssl

_ssl_ctx_backup = getattr(_ssl, "_create_default_https_context", None)
try:
    _ssl._create_default_https_context = _ssl._create_unverified_context  # type: ignore[attr-defined]
except AttributeError:
    pass

_NLTK_RESOURCES = {
    "punkt":     "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet":   "corpora/wordnet",
    "omw-1.4":   "corpora/omw-1.4",
}
for _pkg, _path in _NLTK_RESOURCES.items():
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

# Restore original SSL context
if _ssl_ctx_backup is not None:
    _ssl._create_default_https_context = _ssl_ctx_backup  # type: ignore[attr-defined]

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Module-level singletons (initialised once for efficiency)
# ---------------------------------------------------------------------------
_STOP_WORDS: set = set(stopwords.words("english"))
_LEMMATIZER: WordNetLemmatizer = WordNetLemmatizer()

# Exam-domain words that NLTK treats as stopwords but carry meaning here.
# Remove them from the stopword set so they are preserved.
_DOMAIN_KEEP = {
    "not", "no", "nor", "between", "above", "below", "before",
    "after", "why", "how", "what", "when", "where", "which", "who",
    "define", "explain", "compare", "differentiate", "describe",
    "write", "calculate", "list", "state", "apply",
}
_STOP_WORDS -= _DOMAIN_KEEP


# ---------------------------------------------------------------------------
# Core preprocessing function
# ---------------------------------------------------------------------------

def clean_text(
    text: str,
    lemmatize: bool = True,
    extra_stopwords: list[str] | None = None,
) -> str:
    """
    Clean and normalise a raw exam question string.

    Steps
    -----
    1. **Lowercase**      : "What is BST?" → "what is bst?"
    2. **Remove numbers** : removes standalone digits that add no meaning
    3. **Remove punctuation**: strips all ``string.punctuation`` characters
    4. **Tokenize**       : splits the sentence into a list of word tokens
    5. **Remove stopwords**: drops high-frequency filler words (e.g. "the")
    6. **Lemmatize**      : converts tokens to base form ("running" → "run")
    7. **Rejoin**         : joins filtered tokens back into a single string

    Parameters
    ----------
    text : str
        Raw question string from the dataset.
    lemmatize : bool, optional
        Whether to apply WordNet lemmatization (default: True).
        Set to False for faster processing when root-form isn't needed.
    extra_stopwords : list[str] | None, optional
        Additional domain-specific words to treat as stopwords.

    Returns
    -------
    str
        A cleaned, normalised question string ready for NLP tasks.

    Examples
    --------
    >>> clean_text("What is a Binary Search Tree (BST)?")
    'binary search tree bst'

    >>> clean_text("Explain the ACID properties of a Transaction.")
    'explain acid property transaction'

    >>> clean_text("Define Array.", lemmatize=False)
    'define array'
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # ── Step 1: Lowercase ───────────────────────────────────────────────────
    # Ensures "Array" and "array" are treated as the same token.
    text = text.lower()

    # ── Step 2: Remove numbers ──────────────────────────────────────────────
    # Standalone digits (e.g. "P1:6, P2:8") carry no semantic meaning.
    text = re.sub(r"\b\d+\b", "", text)

    # ── Step 3: Remove punctuation ──────────────────────────────────────────
    # Replaces every character in string.punctuation with a space.
    # Using a space (not empty string) prevents words from merging.
    translator = str.maketrans(string.punctuation, " " * len(string.punctuation))
    text = text.translate(translator)

    # ── Step 4: Collapse extra whitespace ───────────────────────────────────
    text = re.sub(r"\s+", " ", text).strip()

    # ── Step 5: Tokenize ────────────────────────────────────────────────────
    # word_tokenize uses a trained Punkt sentence tokenizer under the hood.
    tokens: list[str] = word_tokenize(text)

    # ── Step 6: Remove stopwords ────────────────────────────────────────────
    # Build the effective stopword set (global set + caller-supplied extras).
    stop_set = _STOP_WORDS.copy()
    if extra_stopwords:
        stop_set.update(w.lower() for w in extra_stopwords)

    tokens = [t for t in tokens if t not in stop_set and t.isalpha()]

    # ── Step 7: Lemmatize ────────────────────────────────────────────────────
    # Reduces inflected forms to their dictionary base word.
    # e.g.  "properties" → "property",  "running" → "run"
    if lemmatize:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]

    # ── Step 8: Rejoin tokens ────────────────────────────────────────────────
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# DataFrame helper
# ---------------------------------------------------------------------------

def preprocess_dataframe(
    df: pd.DataFrame,
    column: str = "question",
    lemmatize: bool = True,
    extra_stopwords: list[str] | None = None,
) -> pd.Series:
    """
    Apply ``clean_text`` to every row in a DataFrame column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that contains the column to preprocess.
    column : str
        Name of the column holding raw question text (default: "question").
    lemmatize : bool
        Passed through to ``clean_text``.
    extra_stopwords : list[str] | None
        Passed through to ``clean_text``.

    Returns
    -------
    pd.Series
        A new Series of cleaned strings, ready to assign back to the DataFrame.

    Example
    -------
    >>> df["cleaned_question"] = preprocess_dataframe(df, column="question")
    """
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    return df[column].apply(
        lambda q: clean_text(q, lemmatize=lemmatize, extra_stopwords=extra_stopwords)
    )


# ---------------------------------------------------------------------------
# Standalone demo — run:  python src/preprocessing.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    print("=" * 65)
    print("  Smart PYQ — Text Preprocessing Demo")
    print("=" * 65)

    # ── Demo 1: Single questions ────────────────────────────────────────────
    sample_questions = [
        "What is a Binary Search Tree (BST)?",
        "Explain the ACID properties of a Transaction.",
        "Apply Dijkstra's algorithm to find the shortest path in a weighted graph.",
        "Differentiate between 2NF and 3NF with suitable examples.",
        "Sort the following sequence using Merge Sort: [38, 27, 43, 3, 9, 82, 10].",
        "What is a Deadlock? State the four necessary conditions for a deadlock to occur.",
    ]

    print("\n📌 Step-by-step preprocessing on individual questions:\n")
    for raw in sample_questions:
        cleaned = clean_text(raw)
        print(f"  RAW    : {raw}")
        print(f"  CLEANED: {cleaned}")
        print()

    # ── Demo 2: Whole CSV dataset column ───────────────────────────────────
    csv_path = os.path.join(
        os.path.dirname(__file__),   # src/
        "..",                        # project root
        "dataset",
        "btech_cse_pyqs.csv",
    )
    csv_path = os.path.normpath(csv_path)

    if os.path.exists(csv_path):
        print("─" * 65)
        print("📂 Preprocessing full dataset column: 'question'\n")

        df = pd.read_csv(csv_path)
        df["cleaned_question"] = preprocess_dataframe(df, column="question")

        # Display first 10 rows side-by-side
        display_cols = ["question", "subject", "topic", "cleaned_question"]
        print(df[display_cols].head(10).to_string(index=True))

        print(f"\n✅ Total rows processed: {len(df)}")
        print(f"   Columns in df: {list(df.columns)}")
    else:
        print(f"⚠️  Dataset not found at: {csv_path}")
        print("   Skipping full-dataset demo.")

    print("\n" + "=" * 65)
    print("  Preprocessing complete. Import and use clean_text() or")
    print("  preprocess_dataframe() in your pipeline.")
    print("=" * 65)
