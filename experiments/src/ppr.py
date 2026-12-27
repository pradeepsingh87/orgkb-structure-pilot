"""HippoRAG-style personalized PageRank over the extracted co-mention entity graph (no LLM)."""
import numpy as np

from .flat import ranking


class PPR:
    def __init__(self, corpus, hybrid, damping=0.5, tol=1e-10, max_iter=1000):
        self.c, self.hybrid, self.damping, self.tol, self.max_iter = corpus, hybrid, damping, tol, max_iter
        self.ents = sorted(corpus.names)
        self.eidx = {e: i for i, e in enumerate(self.ents)}
        n = len(self.ents)
        w = np.zeros((n, n))
        for a, nb in corpus.edges.items():
            for b, wt in nb.items():
                w[self.eidx[a], self.eidx[b]] = wt
        out = w.sum(axis=1, keepdims=True)
        # row-stochastic transition; isolated nodes jump back to the restart distribution
        self.trans = np.divide(w, out, out=np.zeros_like(w), where=out > 0)
        self.dangling = (out[:, 0] == 0)
        self.doc_ent_idx = {d: [self.eidx[e] for e in es] for d, es in corpus.doc_ents.items()}

    def pagerank(self, seeds):
        s = np.zeros(len(self.ents))
        s[[self.eidx[e] for e in seeds]] = 1.0 / len(seeds)
        p = s.copy()
        for _ in range(self.max_iter):
            nxt = (1 - self.damping) * s + self.damping * (p @ self.trans + p[self.dangling].sum() * s)
            if np.abs(nxt - p).sum() < self.tol:
                return nxt
            p = nxt
        return p

    def retrieve(self, q, k):
        c = self.c
        seeds = [e for e in c.gazetteer.link(q["question"]) if e in self.eidx]
        source = "linked"
        if not seeds:
            seeds = sorted({e for d in c.ref_docs(q.get("seed_refs", [])) for e in c.doc_ents.get(d, [])})
            source = "seed_ref_docs"
        hyb = self.hybrid.scores(q["question"])
        if not seeds:
            return dict(docs=[int(i) for i in ranking(hyb)[:k]], calls=1, examined=k, seed_source="fallback_hybrid")
        p = self.pagerank(seeds)
        score = np.array([p[self.doc_ent_idx.get(d, [])].sum() for d in range(len(c.docs))])
        order = sorted(range(len(c.docs)), key=lambda d: (-score[d], -hyb[d], d))
        return dict(docs=order[:k], calls=2, examined=int((score > 0).sum()), seed_source=source)
