import json
from functools import lru_cache

import jieba
from rank_bm25 import BM25Okapi

from app import config


def _tokenize(text: str):
    return [
        token.strip().lower()
        for token in jieba.lcut(text)
        if token.strip()
    ]


@lru_cache(maxsize=1)
def _load_bm25():
    rows = []
    with open(config.BM25_CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    corpus = [_tokenize(row["text"]) for row in rows]
    return BM25Okapi(corpus), rows


def bm25_search(query: str, k: int = 20):
    bm25, rows = _load_bm25()
    tokens = _tokenize(query)

    if not tokens:
        return []

    scores = bm25.get_scores(tokens)
    order = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]

    return [rows[i] for i in order if scores[i] > 0]