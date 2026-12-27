"""Flat retrievers: BM25, dense (MiniLM), and RRF hybrid. Each returns a full ranking of document indices."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

STOP = set("""a an the of to in on for and or is are was were be by with at from as that this which who whom whose
what when where how does do did it its their his her they he she i we you me my our your has have had any
about into than then there these those can should would will""".split())

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, corpus):
        self.bm25 = BM25Okapi([tokenize(t) for t in corpus.texts])

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)


class Dense:
    def __init__(self, corpus):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(DENSE_MODEL, revision=DENSE_REVISION, device="cpu")
        self.emb = self.model.encode(corpus.texts, batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=False)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.emb @ q


def ranking(scores):
    # stable: ties broken by document order
    return np.argsort(-scores, kind="stable")


class Hybrid:
    def __init__(self, bm25, dense, k_rrf=60):
        self.bm25, self.dense, self.k_rrf = bm25, dense, k_rrf

    def scores(self, query):
        n = len(self.bm25.bm25.doc_len)
        fused = np.zeros(n)
        for s in (self.bm25.scores(query), self.dense.scores(query)):
            ranks = np.empty(n)
            ranks[ranking(s)] = np.arange(1, n + 1)
            fused += 1.0 / (self.k_rrf + ranks)
        return fused


BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CE_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class DenseBGE(Dense):
    def __init__(self, corpus):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(BGE_MODEL, revision=BGE_REVISION, device="cpu")
        self.emb = self.model.encode(corpus.texts, batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=False)

    def scores(self, query):
        return super().scores(BGE_QUERY_PREFIX + query)


class CrossEncoderRerank:
    """Rerank the top `pool` documents of a first-stage scorer with a cross-encoder."""

    def __init__(self, corpus, first_stage, pool=50):
        from sentence_transformers import CrossEncoder
        self.c, self.first, self.pool = corpus, first_stage, pool
        self.model = CrossEncoder(CE_MODEL, revision=CE_REVISION, device="cpu")

    def retrieve(self, q, k):
        cand = [int(i) for i in ranking(self.first.scores(q["question"]))[: self.pool]]
        s = self.model.predict([(q["question"], self.c.texts[i]) for i in cand], show_progress_bar=False)
        order = [cand[i] for i in np.argsort(-np.asarray(s), kind="stable")]
        return dict(docs=order[:k], calls=1, examined=self.pool, reranker_pairs=self.pool)


class FlatSystem:
    """Wraps a scorer as a system: one retrieval call, k documents examined."""

    def __init__(self, scorer):
        self.scorer = scorer

    def retrieve(self, q, k):
        order = ranking(self.scorer.scores(q["question"]))
        return dict(docs=[int(i) for i in order[:k]], calls=1, examined=k)
