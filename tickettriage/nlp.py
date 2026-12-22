"""From-scratch NLP: tokenizer, multinomial Naive Bayes, TF-IDF retrieval.

No scikit-learn / external models. Everything is implemented here so the
maths is inspectable and the project runs on the Python standard library.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

STOPWORDS = frozenset(
    "a an the and or but if then else of at by for with about into to from in on is are was were be been "
    "i you he she it we they my your our their me him her us them this that these those am do does did "
    "have has had can could will would should please thanks thank hi hello".split()
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN.findall((text or "").lower())
    # light suffix stemming so refund/refunds, charge/charged share a stem
    stemmed = []
    for tok in tokens:
        for suffix in ("ing", "edly", "ed", "es", "s"):
            if len(tok) > 4 and tok.endswith(suffix):
                tok = tok[: -len(suffix)]
                break
        stemmed.append(tok)
    if keep_stopwords:
        return stemmed
    return [t for t in stemmed if t not in STOPWORDS and len(t) > 1]


class NaiveBayesClassifier:
    """Multinomial Naive Bayes with Laplace smoothing, trained from scratch."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes: list[str] = []
        self.log_prior: dict[str, float] = {}
        self.log_likelihood: dict[str, dict[str, float]] = {}
        self.vocab: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayesClassifier":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and equal length")
        counts: dict[str, Counter] = defaultdict(Counter)
        class_counts: Counter = Counter(labels)
        for text, label in zip(texts, labels):
            counts[label].update(tokenize(text))
            self.vocab.update(tokenize(text))
        if not self.vocab:
            raise ValueError("no usable tokens in training texts")
        self.classes = sorted(class_counts)
        total = len(labels)
        v = len(self.vocab)
        for cls in self.classes:
            self.log_prior[cls] = math.log(class_counts[cls] / total)
            denom = sum(counts[cls].values()) + self.alpha * v
            self.log_likelihood[cls] = {
                w: math.log((counts[cls][w] + self.alpha) / denom) for w in self.vocab
            }
            self.log_likelihood[cls]["__unk__"] = math.log(self.alpha / denom)
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        if not self.classes:
            raise RuntimeError("classifier is not fitted")
        tokens = [t for t in tokenize(text) if t in self.vocab]
        scores = {}
        for cls in self.classes:
            ll = self.log_likelihood[cls]
            scores[cls] = self.log_prior[cls] + sum(ll[t] for t in tokens)
        peak = max(scores.values())
        exps = {c: math.exp(s - peak) for c, s in scores.items()}
        total = sum(exps.values()) or 1.0
        return {c: exps[c] / total for c in self.classes}

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        proba = self.predict_proba(text)
        best = max(proba, key=proba.get)
        return best, proba[best], proba


class TfidfRetriever:
    """TF-IDF cosine retrieval implemented from scratch over a small KB."""

    def __init__(self):
        self.doc_ids: list[str] = []
        self.idf: dict[str, float] = {}
        self.doc_vectors: list[dict[str, float]] = []

    def fit(self, doc_ids: list[str], texts: list[str]) -> "TfidfRetriever":
        if len(doc_ids) != len(texts) or not texts:
            raise ValueError("doc_ids and texts must be non-empty and equal length")
        self.doc_ids = list(doc_ids)
        tokenised = [tokenize(t) for t in texts]
        df: Counter = Counter()
        for toks in tokenised:
            df.update(set(toks))
        n = len(texts)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}
        self.doc_vectors = [self._vectorise(toks) for toks in tokenised]
        return self

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {w: (1 + math.log(c)) * self.idf.get(w, 0.0) for w, c in tf.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        if not self.doc_ids:
            raise RuntimeError("retriever is not fitted")
        qvec = self._vectorise(tokenize(query))
        scored = []
        for doc_id, dvec in zip(self.doc_ids, self.doc_vectors):
            score = sum(qvec[w] * dvec.get(w, 0.0) for w in qvec)
            scored.append((doc_id, round(float(score), 6)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(0, top_k)]
