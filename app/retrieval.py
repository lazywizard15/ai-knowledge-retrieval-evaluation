from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import re
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer


def _stem_token(token: str) -> str:
    token = token.lower()
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ation"):
        token = token[:-3]  # escalation -> escalat
    elif len(token) > 5 and token.endswith("ion"):
        token = token[:-3]
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


SYNONYMS = {
    "fresh": "current recent",
    "search": "retrieval",
    "credentials": "credential",
    "urgent": "priority critical",
}


def _expand_query(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    extras = [SYNONYMS[t] for t in tokens if t in SYNONYMS]
    return text + (" " + " ".join(extras) if extras else "")


STEMMED_STOP_WORDS = {_stem_token(w) for w in ENGLISH_STOP_WORDS}


def _normalize_text(text: str) -> str:
    stems = [_stem_token(x) for x in re.findall(r"[a-z0-9]+", text.lower())]
    return " ".join(x for x in stems if x not in STEMMED_STOP_WORDS)


@dataclass(frozen=True)
class SearchHit:
    text: str
    score: float
    index: int


def chunk_text(text: str, max_words: int = 90, overlap_words: int = 15) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [text.strip()]
    chunks: list[str] = []
    stride = max(1, max_words - overlap_words)
    for start in range(0, len(words), stride):
        chunk = words[start:start + max_words]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + max_words >= len(words):
            break
    return chunks


class HybridRetriever:
    """Local hybrid retrieval with sparse TF-IDF + LSA semantic vectors + lexical reranking.

    The implementation is intentionally dependency-light and reproducible. It exposes
    deterministic ranking that can be evaluated with standard IR metrics without
    requiring an external embedding service.
    """

    def __init__(
        self,
        documents: Iterable[str],
        sparse_weight: float = 0.62,
        min_score: float = 0.075,
    ):
        self.documents = [d.strip() for d in documents if d.strip()]
        if len(self.documents) < 2:
            raise ValueError("at least two documents are required")
        self.sparse_weight = sparse_weight
        self.min_score = min_score
        self.vectorizer = TfidfVectorizer(
            stop_words=None, ngram_range=(1, 2), sublinear_tf=True,
            preprocessor=_normalize_text, lowercase=False
        )
        self.sparse_matrix = self.vectorizer.fit_transform(self.documents)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.char_matrix = self.char_vectorizer.fit_transform(self.documents)

        max_components = min(48, self.sparse_matrix.shape[0] - 1, self.sparse_matrix.shape[1] - 1)
        self._has_dense = max_components >= 2
        if self._has_dense:
            self.svd = TruncatedSVD(n_components=max_components, random_state=42)
            dense = self.svd.fit_transform(self.sparse_matrix)
            self.normalizer = Normalizer(copy=False)
            self.dense_matrix = self.normalizer.fit_transform(dense)
        else:
            self.svd = None
            self.normalizer = None
            self.dense_matrix = None

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {_stem_token(x) for x in re.findall(r"[a-z0-9]+", text.lower()) if len(x) > 2}

    def _scores(self, query: str) -> np.ndarray:
        expanded_query = _expand_query(query)
        q_sparse = self.vectorizer.transform([expanded_query])
        sparse_scores = cosine_similarity(q_sparse, self.sparse_matrix).ravel()
        q_char = self.char_vectorizer.transform([expanded_query])
        char_scores = cosine_similarity(q_char, self.char_matrix).ravel()
        if not self._has_dense:
            combined = 0.72 * sparse_scores + 0.28 * char_scores
        else:
            q_dense = self.svd.transform(q_sparse)
            q_dense = self.normalizer.transform(q_dense)
            dense_scores = np.clip(cosine_similarity(q_dense, self.dense_matrix).ravel(), 0.0, 1.0)
            combined = 0.46 * sparse_scores + 0.24 * char_scores + 0.30 * dense_scores

        q_terms = self._terms(expanded_query)
        if q_terms:
            lexical = np.array([
                len(q_terms & self._terms(doc)) / len(q_terms)
                for doc in self.documents
            ])
            combined = 0.88 * combined + 0.12 * lexical
        return combined

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        if not query.strip():
            return []
        q_sparse = self.vectorizer.transform([_expand_query(query)])
        if q_sparse.nnz < 2:
            return []
        scores = self._scores(query)
        order = scores.argsort()[::-1][: max(1, k)]
        return [
            SearchHit(text=self.documents[i], score=float(scores[i]), index=int(i))
            for i in order
            if scores[i] >= self.min_score
        ]


Retriever = HybridRetriever
