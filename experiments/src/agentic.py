"""Rule-based iterative retrieval controller (IRCoT-style hop retrieval, no LLM)."""
import re

from .flat import ranking, tokenize


def merge(rankings, k, scheme, k_rrf=60):
    if scheme == "rrf":
        score = {}
        for r in rankings:
            for pos, d in enumerate(r):
                score[d] = score.get(d, 0.0) + 1.0 / (k_rrf + pos + 1)
        return [d for d, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))][:k]
    if scheme == "interleave":
        out = []
        for pos in range(max(len(r) for r in rankings)):
            for r in rankings:
                if pos < len(r) and r[pos] not in out:
                    out.append(r[pos])
                    if len(out) == k:
                        return out
        return out
    if scheme == "step1_first":
        # half the budget from the first hop, the rest interleaved from later hops
        if len(rankings) == 1:
            return rankings[0][:k]
        out = list(rankings[0][: (k + 1) // 2])
        rest = merge(rankings[1:], len(rankings[0]), "interleave")
        out += [d for d in rest if d not in out][: k - len(out)]
        return out
    raise ValueError(scheme)


class AgenticIter:
    def __init__(self, corpus, hybrid, read_m=2, max_new=3, merge_scheme="rrf", edge_filter=None, max_steps=3,
                 sentence_focus=False):
        self.c, self.hybrid = corpus, hybrid
        self.sentence_focus = sentence_focus
        self.read_m, self.max_new, self.merge_scheme = read_m, max_new, merge_scheme
        self.edge_filter, self.max_steps = edge_filter, max_steps

    def _focus_entities(self, d, query, visited, refs):
        """Entities in the sentence of doc d that best matches the query (token overlap, +2 if it names a
        visited entity or a seed ref), restricted to the doc's extracted mentions."""
        qtok = set(tokenize(query))
        mentioned = set(self.c.doc_ents.get(d, []))
        best, best_score = [], -1.0
        for sent in re.split(r"(?<=[.!?])\s+|\n+", self.c.texts[d]):
            ents = [e for e in self.c.gazetteer.link(sent) if e in mentioned]
            if not ents:
                continue
            score = len(qtok & set(tokenize(sent)))
            if any(e in visited for e in ents) or any(r.lower() in sent.lower() for r in refs):
                score += 2
            if score > best_score:
                best, best_score = ents, score
        return best

    def _linked(self, e, visited):
        if self.edge_filter is None or not visited:
            return True
        return any(self.c.edges.get(e, {}).get(v, 0) >= self.edge_filter for v in visited)

    def retrieve(self, q, k):
        c = self.c
        visited = list(c.gazetteer.link(q["question"]))
        read = set()
        rankings, trace = [], []
        query = q["question"]
        for step in range(self.max_steps):
            order = [int(i) for i in ranking(self.hybrid.scores(query))]
            rankings.append(order[:k])
            to_read = [d for d in order if d not in read][: self.read_m]
            read |= set(to_read)
            if self.sentence_focus:
                new = []
                for d in to_read:
                    for e in self._focus_entities(d, query, visited, q.get("seed_refs", [])):
                        if e not in visited and e not in new and self._linked(e, visited):
                            new.append(e)
                new = new[: self.max_new]
            else:
                # salience of an entity in the documents just read: mention count x IDF
                sal = {}
                for d in to_read:
                    for e, cnt in c.doc_counts.get(d, {}).items():
                        if e not in visited and self._linked(e, visited):
                            sal[e] = sal.get(e, 0.0) + cnt * c.idf[e]
                new = [e for e, _ in sorted(sal.items(), key=lambda x: (-x[1], x[0]))][: self.max_new]
            trace.append(dict(step=step + 1, query=query, read=[c.ids[d] for d in to_read],
                              new_entities=new))
            if not new or step == self.max_steps - 1:
                break
            visited += new
            query = q["question"] + " " + " ".join(c.names[e] for e in new)
        docs = merge(rankings, k, self.merge_scheme)
        examined = len(set().union(*map(set, rankings)))
        return dict(docs=docs, calls=len(rankings), examined=examined, steps=len(rankings), trace=trace)
