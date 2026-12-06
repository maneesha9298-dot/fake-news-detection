"""Text cleaning utilities (pure Python + scikit-learn stop-word list)."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
REUTERS_RE = re.compile(r"\breuters\b", re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTISPACE_RE = re.compile(r"\s+")

# Keep negations: they carry meaning in news claims ("not", "no", "never")
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "never", "nothing", "none"}


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/HTML/punctuation/numbers, remove stop words."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = REUTERS_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    tokens = [t for t in text.split()
            if t not in STOP_WORDS and (len(t) > 2 or t == "no")]
    return " ".join(tokens)
