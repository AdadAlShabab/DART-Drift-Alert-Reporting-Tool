"""Text helpers: tokenisation, hashed embeddings, vocabulary statistics.

Embeddings are a deterministic hashing trick rather than a neural encoder so the
tool stays dependency-free. It preserves the property we need -- documents with
similar vocabulary land close together -- and the report labels them honestly as
hashed lexical embeddings (not semantic).
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had",
    "has", "have", "he", "her", "his", "i", "if", "in", "is", "it", "its", "me",
    "my", "not", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "then", "there", "they", "this", "to", "was", "we", "were", "what",
    "when", "which", "who", "will", "with", "you", "your",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return tokens


def _bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    sign = 1.0 if value & 1 else -1.0
    return (value >> 1) % dim, sign


def embed_texts(texts: Sequence[str], dim: int = 128) -> np.ndarray:
    """L2-normalised hashed bag-of-words embeddings."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = tokenize(text)
        if not tokens:
            continue
        for token in tokens:
            idx, sign = _bucket(token, dim)
            out[row, idx] += sign
        norm = float(np.linalg.norm(out[row]))
        if norm > 0:
            out[row] /= norm
    return out


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0 if na == nb else 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def embedding_bootstrap_std(
    embeddings: np.ndarray, centroid: np.ndarray, n_boot: int = 40, seed: int = 0
) -> float:
    """Sampling std of the centroid-to-centroid cosine distance.

    This gives the embedding drift test a null scale computed from the reference
    data itself, so a 5,000-document live batch is not compared against a
    full-reference centroid as if the two had equal precision.
    """
    n = embeddings.shape[0]
    if n < 50:
        return 0.05
    rng = np.random.default_rng(seed)
    size = min(500, max(50, n // 4))
    distances = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=size, replace=False)
        sample_centroid = embeddings[idx].mean(axis=0)
        distances.append(cosine_distance(sample_centroid, centroid))
    std = float(np.std(distances, ddof=1))
    return max(std, 1e-3)
