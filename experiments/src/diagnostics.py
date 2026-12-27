"""Diagnostics that use evaluation labels. These are analyses, NOT deployable systems.

OracleBridge: the agentic hop controller, but the entities added at hop i are the gold `bridge_entities`
up to position i (perfect sub-question answering). It bounds what iterative retrieval could reach if bridge
identification were solved, separating bridge-finding errors from evidence-retrieval errors.
"""
from .agentic import merge
from .flat import ranking


class OracleBridge:
    def __init__(self, corpus, hybrid, merge_scheme="step1_first"):
        self.c, self.hybrid, self.merge_scheme = corpus, hybrid, merge_scheme

    def retrieve(self, q, k):
        bridges = q.get("bridge_entities", [])
        rankings = []
        for i in range(len(bridges) + 1):
            query = q["question"] + "".join(" " + self.c.names.get(e, e) for e in bridges[:i])
            rankings.append([int(d) for d in ranking(self.hybrid.scores(query))][:k])
        docs = merge(rankings, k, self.merge_scheme)
        return dict(docs=docs, calls=len(rankings), examined=len(set().union(*map(set, rankings))),
                    steps=len(rankings))
