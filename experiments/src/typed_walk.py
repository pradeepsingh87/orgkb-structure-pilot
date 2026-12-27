"""typed_walk: deployable typed bridge walk (no gold data; never reads data/world/).

The relation path comes from the same cue parser as the typed-graph oracle. Bridges are resolved by walking the
extracted co-mention graph, at each hop taking the strongest neighbor whose directory type matches the type the
parsed relation requires. Retrieval is the same as TypedGraphRetriever: hop i queries question + bridge names 1..i,
and the hop rankings are merged with equal slots. Design fixed a priori in PLAN_round2.md (round 3).
"""
import re
from collections import Counter

from .agentic import merge
from .flat import ranking
from .typed_oracle import CUE_RE, TRANSITIONS, parse_path

NEXT_TYPE = {rel: nxt for steps in TRANSITIONS.values() for rel, _, nxt in steps}
DIRECTORY_TYPES = {"person", "team", "department", "project"}


class DirectoryTypes:
    """The view of entity types that parse_path needs, built from the directory only."""

    def __init__(self, directory):
        self.type = {e["id"]: e["type"] for e in directory}


def interleave(rankings, k):
    out, seen = [], set()
    for i in range(max((len(r) for r in rankings), default=0)):
        for r in rankings:
            if i < len(r) and r[i] not in seen:
                seen.add(r[i])
                out.append(r[i])
    return out[:k]


class TypedWalk:
    def __init__(self, corpus, scorer, beam=1):
        self.c, self.scorer, self.beam = corpus, scorer, beam
        self.types = DirectoryTypes(corpus.directory)

    def anchor(self, q):
        text, low = q["question"], q["question"].lower()
        cues = {m.lastgroup for m in CUE_RE.finditer(text)}
        for ref in q.get("seed_refs", []):
            pos = low.find(ref.lower())
            if pos < 0:
                continue
            span = (pos, pos + len(ref))
            if re.fullmatch(r"INC-\d+", ref):
                return ("ref", ref), "incident", span
            if ref.lower() in self.c.gazetteer.alias_to_id:
                continue
            if "EXPERT" in cues:
                return ("ref", ref), "skill", span
            if "DECIDE" in cues:
                return ("ref", ref), "decision", span
        m = next(self.c.gazetteer.pattern.finditer(text), None)
        if m:
            eid = self.c.gazetteer.alias_to_id[m.group(0).lower()]
            return eid, self.types.type.get(eid), (m.start(), m.end())
        return None, None, None

    def neighbors(self, node):
        if isinstance(node, tuple):
            cnt = Counter()
            for i in self.c.ref_docs([node[1]]):
                cnt.update(self.c.doc_ents.get(i, []))
            return dict(cnt)
        return self.c.edges.get(node, {})

    def walk(self, q):
        anchor, steps, _ = parse_path(q, self.types, self.c.gazetteer, anchor_fn=self.anchor)
        if anchor is None:
            return steps, []
        frontier, visited, hops = [anchor], {anchor}, []
        for rel, _ in steps[:-1]:
            need = NEXT_TYPE.get(rel)
            if need not in DIRECTORY_TYPES:
                break
            score = {}
            for f in frontier:
                for n, w in self.neighbors(f).items():
                    if n not in visited and self.types.type.get(n) == need:
                        score[n] = max(score.get(n, 0), w)
            if not score:
                break
            cands = sorted(score, key=lambda n: (-score[n], n))[: self.beam]
            hops.append(cands)
            visited.update(cands)
            frontier = cands
        return steps, hops

    def retrieve(self, q, k):
        steps, hops = self.walk(q)
        top1 = [h[0] for h in hops]
        name = lambda e: self.c.names.get(e, e)  # noqa: E731
        per_hop = [[int(d) for d in ranking(self.scorer.scores(q["question"]))][:k]]
        n_queries, seen = 1, set(per_hop[0])
        for i, cands in enumerate(hops):
            prefix = q["question"] + "".join(" " + name(b) for b in top1[:i])
            rs = [[int(d) for d in ranking(self.scorer.scores(prefix + " " + name(c)))][:k] for c in cands]
            n_queries += len(rs)
            seen.update(*map(set, rs))
            per_hop.append(interleave(rs, k))
        docs = merge(per_hop, k, "interleave")
        examined = len(seen)
        return dict(docs=docs, calls=n_queries + 1, examined=examined, bridges=top1,
                    candidates=hops, parsed_steps=steps)
