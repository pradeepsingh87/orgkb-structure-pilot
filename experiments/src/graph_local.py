"""GraphRAG-local style retrieval over the extracted co-mention graph."""
from .flat import ranking


class GraphLocal:
    def __init__(self, corpus, hybrid, min_weight=1, max_neighbors=None, ref_entities=False):
        self.c, self.hybrid = corpus, hybrid
        self.min_weight, self.max_neighbors, self.ref_entities = min_weight, max_neighbors, ref_entities

    def retrieve(self, q, k):
        c = self.c
        seeds = c.gazetteer.link(q["question"])
        ref_docs = c.ref_docs(q.get("seed_refs", []))
        if self.ref_entities:
            for i in sorted(ref_docs):
                seeds += [e for e in c.doc_ents.get(i, []) if e not in seeds]
        scores = self.hybrid.scores(q["question"])
        order = ranking(scores)
        if not seeds and not ref_docs:
            return dict(docs=[int(i) for i in order[:k]], calls=1, examined=k, seeds=[], neighbors=[],
                        fallback=True)
        cand = set(ref_docs)
        neighbors = []
        for s in seeds:
            cand |= c.ent_docs.get(s, set())
            nb = [(w, e) for e, w in c.edges.get(s, {}).items() if w >= self.min_weight and e not in seeds]
            nb.sort(key=lambda x: (-x[0], x[1]))
            if self.max_neighbors is not None:
                nb = nb[: self.max_neighbors]
            for _, e in nb:
                if e not in neighbors:
                    neighbors.append(e)
        for e in neighbors:
            cand |= c.ent_docs.get(e, set())
        ranked = [int(i) for i in order if int(i) in cand]
        docs = ranked[:k]
        if len(docs) < k:
            docs += [int(i) for i in order if int(i) not in cand][: k - len(docs)]
        return dict(docs=docs, calls=1, examined=max(len(cand), k), seeds=seeds, neighbors=neighbors,
                    fallback=False)
