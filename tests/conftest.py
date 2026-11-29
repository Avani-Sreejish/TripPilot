import hashlib
import math
import re

import pytest


def fake_embed(texts, task_type="RETRIEVAL_DOCUMENT", dim=256):
    """Deterministic hashed bag-of-words embedding so RAG tests need no API."""
    vectors = []
    for text in texts:
        v = [0.0] * dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


@pytest.fixture
def embedder():
    return fake_embed
