"""
Text preprocessing (Sections 1 and 2 of the course).

Pipeline, exactly as taught:

    raw text -> word_tokenize -> lowercase + isalpha -> stop words -> stem / lemmatize

The SAME pipeline is applied to the documents and to the query (quiz Q11).

Stemmers available (Section 2):
    none      keep the word as it is
    porter    PorterStemmer      (the course's "best default for IR")
    snowball  SnowballStemmer("english")   "Porter2"
    lancaster LancasterStemmer   most aggressive
    lemma     WordNetLemmatizer  (verb form first, then noun form)
"""

import re
from typing import Dict, Iterable, List, Optional, Set

import nltk
from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer, WordNetLemmatizer

STEMMER_CHOICES = ["porter", "snowball", "lancaster", "lemma", "none"]
STEMMER_LABELS = {
    "porter": "Porter stemmer",
    "snowball": "Snowball stemmer",
    "lancaster": "Lancaster stemmer",
    "lemma": "WordNet lemmatizer",
    "none": "No stemming",
}

# ----------------------------------------------------------------------------
# NLTK data (downloaded once; the code keeps working offline with fallbacks)
# ----------------------------------------------------------------------------
_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("tokenizers/punkt", "punkt"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_data() -> None:
    for path, name in _RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception:
                pass


ensure_nltk_data()

_FALLBACK_STOPS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her", "it", "its",
    "they", "them", "their", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as",
    "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "should", "now",
}

try:
    from nltk.corpus import stopwords as _sw
    STOP_WORDS: Set[str] = set(_sw.words("english"))
except Exception:
    STOP_WORDS = set(_FALLBACK_STOPS)


def word_tokenize(text: str) -> List[str]:
    """NLTK word_tokenize (Section 1); a regex fallback keeps things working offline."""
    try:
        return nltk.word_tokenize(text)
    except LookupError:
        return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]", text)


def tokenize(text: str, alnum: bool = True) -> List[str]:
    """
    word_tokenize -> lowercase -> drop punctuation (Section 2 recipe).

    The section keeps tokens with `isalpha()`.  We keep `isalnum()` by default so that terms such as
    "bm25", "python3" or "mp3" are not lost; `alnum=False` gives the exact section behaviour.
    Step 10 compares both (on CISI the difference is negligible).
    """
    if not text:
        return []
    keep = str.isalnum if alnum else str.isalpha
    return [t.lower() for t in word_tokenize(text) if keep(t)]


class Preprocessor:
    """One configurable pipeline, used for documents AND queries."""

    def __init__(self, stemmer: str = "porter", remove_stopwords: bool = True, alnum: bool = True):
        if stemmer not in STEMMER_CHOICES:
            raise ValueError(f"stemmer must be one of {STEMMER_CHOICES}")
        self.stemmer_name = stemmer
        self.remove_stopwords = remove_stopwords
        self.alnum = alnum
        self._cache: Dict[str, str] = {}
        self._porter = PorterStemmer()
        self._snowball = SnowballStemmer("english")
        self._lancaster = LancasterStemmer()
        self._lemmatizer: Optional[WordNetLemmatizer] = WordNetLemmatizer() if stemmer == "lemma" else None

    def __repr__(self) -> str:
        return f"Preprocessor(stemmer={self.stemmer_name!r}, remove_stopwords={self.remove_stopwords}, alnum={self.alnum})"

    @property
    def label(self) -> str:
        stops = "stop words removed" if self.remove_stopwords else "stop words kept"
        return f"{STEMMER_LABELS[self.stemmer_name]} + {stops}"

    # -- single word ---------------------------------------------------------
    def normalize_word(self, word: str) -> str:
        """Stem / lemmatize ONE lowercase word (stem() expects one word: quiz Q30)."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        name = self.stemmer_name
        if name == "porter":
            out = self._porter.stem(word)
        elif name == "snowball":
            out = self._snowball.stem(word)
        elif name == "lancaster":
            out = self._lancaster.stem(word)
        elif name == "lemma":
            out = self._lemmatizer.lemmatize(self._lemmatizer.lemmatize(word, "v"), "n")
        else:
            out = word
        self._cache[word] = out
        return out

    def is_stop(self, word: str) -> bool:
        return self.remove_stopwords and word in STOP_WORDS

    # -- whole text -------------------------------------------------------------
    def __call__(self, text: str) -> List[str]:
        return self.process(text)

    def process(self, text: str) -> List[str]:
        out = []
        for tok in tokenize(text, self.alnum):
            if self.is_stop(tok):
                continue
            out.append(self.normalize_word(tok))
        return out

    def steps(self, text: str) -> Dict[str, List[str]]:
        """Every stage of the pipeline (for the 'Preprocessing lab' screen)."""
        raw = word_tokenize(text) if text else []
        keep = str.isalnum if self.alnum else str.isalpha
        alpha = [t.lower() for t in raw if keep(t)]
        no_stop = [t for t in alpha if not self.is_stop(t)]
        final = [self.normalize_word(t) for t in no_stop]
        return {"1. tokens": raw, "2. lowercase + drop punctuation": alpha,
                "3. stop words removed": no_stop, "4. " + STEMMER_LABELS[self.stemmer_name]: final}


# ----------------------------------------------------------------------------
# Snippets with highlighted query words (Step 8: "snippet")
# ----------------------------------------------------------------------------
_MARK = ("<mark style='background:#fde68a;color:#78350f;padding:0 3px;"
         "border-radius:4px;font-weight:600'>{}</mark>")


def query_terms(query: str, pre: Preprocessor) -> Set[str]:
    return set(pre.process(query))


def make_snippet(text: str, terms: Iterable[str], pre: Preprocessor,
                 width: int = 38, highlight: bool = True) -> str:
    """A short window of `text` around the first query word, query words in <mark>."""
    if not text:
        return ""
    terms = set(terms)
    words = text.split()
    hits = []
    for i, w in enumerate(words):
        clean = re.sub(r"[^A-Za-z]", "", w).lower()
        if clean and not pre.is_stop(clean) and pre.normalize_word(clean) in terms:
            hits.append(i)
    start = max(0, hits[0] - width // 3) if hits else 0
    end = min(len(words), start + width)
    window = words[start:end]
    if highlight:
        hit_set = {h - start for h in hits if start <= h < end}
        window = [_MARK.format(w) if i in hit_set else w for i, w in enumerate(window)]
    snippet = " ".join(window)
    return ("… " if start > 0 else "") + snippet + (" …" if end < len(words) else "")
