"""ORACLE DIAGNOSTIC (upper bound, not a method): retrieval guided by a gold typed graph.

This is the only module that reads data/world/world.json. It builds a typed relation graph, parses each multi-hop
question's relation path from its text with deterministic regex rules (written from dev questions only),
traverses the graph from the anchor to the bridge entities, and retrieves with question + resolved bridge names.
The graph can be corrupted (wrong same-type targets, or dropped edges) to measure how much typed-edge quality matters.
"""
import json
import random
import re

from .agentic import merge
from .common import DATA
from .flat import ranking

CHAIN_RELATIONS = {"depends_on", "leads_project", "owns_project", "has_skill", "member_of", "team_in_dept",
                   "leads_team", "heads_dept", "reports_to", "incident_project", "incident_reporter",
                   "incident_resolver", "decision_by"}

# relation cue classes; longest alternatives first so "team lead" wins over "team", "skip-level manager" over "manager"
CUES = [
    ("SKIP", r"skip-level(?: manager)?"),
    ("LEAD", r"team lead|project lead|lead(?:s|ing|er)?|runs|run|heads?|driving|in charge of"),
    ("OWN", r"owning team|owns|owned by|own|responsible for"),
    ("UPSTREAM", r"upstream dependency|upstream|builds on(?: top of)?|depends on|blocked on|relies on|built on"),
    ("AFFECT", r"affected by|affecting|affected|impacted|hit|impact"),
    ("FLAG", r"first flagged|flagged|reporter|reported|opened|raised"),
    ("RESOLVE", r"resolver|resolved|rolled out the fix|fixed"),
    ("MANAGER", r"manager|manages|managed|reports? to|report into|boss"),
    ("EXPERT", r"resident expert|go-to person|expert"),
    ("DECIDE", r"signed off|made the call|decided|decision maker"),
    ("DEPT", r"department|org\b|sits? in|part of"),
    ("TEAM", r"team|works? in|works? on|belongs? to|is on"),
]
CUE_RE = re.compile("|".join(f"(?P<{n}>(?<!\\w)(?:{p})(?!\\w))" for n, p in CUES), re.IGNORECASE)

# (state type, cue class) -> (relation, direction, next type); a SKIP cue expands to two reports_to hops
TRANSITIONS = {
    ("incident", "AFFECT"): [("incident_project", "fwd", "project")],
    ("incident", "FLAG"): [("incident_reporter", "fwd", "person")],
    ("incident", "RESOLVE"): [("incident_resolver", "fwd", "person")],
    ("project", "UPSTREAM"): [("depends_on", "fwd", "project")],
    ("project", "OWN"): [("owns_project", "fwd", "team")],
    ("project", "TEAM"): [("owns_project", "fwd", "team")],
    ("project", "LEAD"): [("leads_project", "fwd", "person")],
    ("team", "LEAD"): [("leads_team", "fwd", "person")],
    ("team", "DEPT"): [("team_in_dept", "fwd", "department")],
    ("department", "LEAD"): [("heads_dept", "fwd", "person")],
    ("person", "TEAM"): [("member_of", "fwd", "team")],
    ("person", "MANAGER"): [("reports_to", "fwd", "person")],
    ("person", "SKIP"): [("reports_to", "fwd", "person"), ("reports_to", "fwd", "person")],
    ("skill", "EXPERT"): [("has_skill", "rev", "person")],
    ("decision", "DECIDE"): [("decision_by", "fwd", "person")],
}

TYPE_NOUN = {("team", "TEAM"), ("department", "DEPT")}


def load_world():
    return json.loads((DATA / "world" / "world.json").read_text())


class TypedGraph:
    def __init__(self, world, directory):
        self.type = {e["id"]: e["type"] for e in directory}
        self.names = {e["id"]: e["name"] for e in directory}
        for inc in world["incidents"]:
            self.type[inc["id"]] = "incident"
        for d in world["decisions"]:
            self.type[d["id"]] = "decision"
        pname = {p["id"]: p["name"] for p in world["projects"]}
        self.decision_text = {d["id"]: d["text"].replace("{P}", pname[d["project"]]) for d in world["decisions"]}
        self.skills = sorted({f["o"] for f in world["facts"] if f["type"] == "has_skill"})
        for s in self.skills:
            self.type[f"skill:{s}"] = "skill"
        self.edges = []
        for f in world["facts"]:
            if f["type"] in CHAIN_RELATIONS:
                o = f"skill:{f['o']}" if f["type"] == "has_skill" else f["o"]
                self.edges.append((f["s"], f["type"], o))

    def corrupted(self, precision=1.0, drop=0.0, seed=13):
        """Copy with round((1-precision)*E) edges given a wrong same-type endpoint (the traversal target:
        the object, or the person for has_skill) and round(drop*E) edges removed."""
        rng = random.Random(seed)
        g = object.__new__(TypedGraph)
        g.__dict__.update(self.__dict__)
        edges = list(self.edges)
        n = len(edges)
        idx = list(range(n))
        rng.shuffle(idx)
        n_bad = round((1 - precision) * n)
        pools = {}
        for node, t in self.type.items():
            pools.setdefault(t, []).append(node)
        for t in pools:
            pools[t].sort()
        for i in idx[:n_bad]:
            s, r, o = edges[i]
            if r == "has_skill":
                s = rng.choice([x for x in pools["person"] if x != s])
            else:
                o = rng.choice([x for x in pools[self.type[o]] if x != o])
            edges[i] = (s, r, o)
        if drop:
            dropped = set(idx[n_bad:n_bad + round(drop * n)])
            edges = [e for i, e in enumerate(edges) if i not in dropped]
        g.edges = edges
        g._index()
        return g

    def _index(self):
        self.fwd, self.rev = {}, {}
        for s, r, o in self.edges:
            self.fwd.setdefault((s, r), []).append(o)
            self.rev.setdefault((o, r), []).append(s)
        for d in (self.fwd, self.rev):
            for key in d:
                d[key].sort()

    def step(self, node, rel, direction):
        if not hasattr(self, "fwd"):
            self._index()
        out = (self.fwd if direction == "fwd" else self.rev).get((node, rel), [])
        return out[0] if out else None

    def name(self, node):
        if node.startswith("skill:"):
            return node[6:]
        return self.names.get(node, node)


def resolve_anchor(q, graph, gazetteer):
    """Anchor node and its character span in the question: incident id / skill / decision text from seed_refs,
    otherwise the first gazetteer-linked entity."""
    text = q["question"]
    low = text.lower()
    for ref in q.get("seed_refs", []):
        pos = low.find(ref.lower())
        if pos < 0:
            continue
        span = (pos, pos + len(ref))
        if re.fullmatch(r"INC-\d+", ref):
            return ref, "incident", span
        if ref in graph.skills:
            return f"skill:{ref}", "skill", span
        for did, dtext in graph.decision_text.items():
            if ref.lower() == dtext.lower() or ref.lower() in dtext.lower():
                return did, "decision", span
    m = next(gazetteer.pattern.finditer(text), None)
    if m:
        eid = gazetteer.alias_to_id[m.group(0).lower()]
        return eid, graph.type.get(eid), (m.start(), m.end())
    return None, None, None


def parse_path(q, graph, gazetteer, anchor_fn=None):
    """Typed state machine over relation cues. Cue order: the cue right after the anchor first, then cues to the
    left of the anchor (nearest first), then remaining cues to the right (nearest first). At each state the first
    remaining cue with a valid transition is consumed. `anchor_fn(q)` replaces the gold-graph anchor resolver."""
    anchor, atype, span = anchor_fn(q) if anchor_fn else resolve_anchor(q, graph, gazetteer)
    if anchor is None:
        return None, [], None
    text = q["question"]
    cues = [(m.lastgroup, m.start(), m.end()) for m in CUE_RE.finditer(text)
            if m.end() <= span[0] or m.start() >= span[1]]
    right = sorted([c for c in cues if c[1] >= span[1]], key=lambda c: c[1])
    left = sorted([c for c in cues if c[2] <= span[0]], key=lambda c: -c[2])
    adjacent = [c for c in right[:1]
                if re.fullmatch(r"(?:\s+(?:project|team|department))?(?:'s)?\s*", text[span[1]:c[1]])]
    order = adjacent + left + [c for c in right if c not in adjacent]
    steps, state = [], atype
    while True:
        # a cue that names the current node's own type ("the team ...") describes it rather than adding a hop
        order = [c for c in order if (state, c[0]) not in TYPE_NOUN]
        for i, (cls, _, _) in enumerate(order):
            if (state, cls) in TRANSITIONS:
                for rel, d, nxt in TRANSITIONS[(state, cls)]:
                    steps.append([rel, d])
                    state = nxt
                order.pop(i)
                break
        else:
            break
    return anchor, steps, atype


def gold_anchor(q):
    a = q["query"]["anchor"]
    return a if re.fullmatch(r"(INC-\d+|dec_\d+|[a-z]+_[a-z0-9_]+)", a) else f"skill:{a}"


class TypedGraphRetriever:
    """ORACLE DIAGNOSTIC. Bridges come from traversing `graph` along the parsed (or gold) path; hop i queries
    question + names of bridges 1..i; hop rankings are merged with `merge_scheme` (interleave = equal slots)."""

    def __init__(self, corpus, scorer, graph, path="parsed", merge_scheme="interleave"):
        self.c, self.scorer, self.graph, self.path, self.merge_scheme = corpus, scorer, graph, path, merge_scheme

    def bridges(self, q):
        if self.path == "gold":
            anchor, steps = gold_anchor(q), q["query"]["steps"]
        else:
            anchor, steps, _ = parse_path(q, self.graph, self.c.gazetteer)
        if anchor is None:
            return []
        node, out = anchor, []
        for rel, d in steps[:-1]:
            node = self.graph.step(node, rel, d)
            if node is None:
                break
            out.append(node)
        return out

    def retrieve(self, q, k):
        br = self.bridges(q)
        rankings = []
        for i in range(len(br) + 1):
            query = q["question"] + "".join(" " + self.graph.name(b) for b in br[:i])
            rankings.append([int(d) for d in ranking(self.scorer.scores(query))][:k])
        docs = merge(rankings, k, self.merge_scheme)
        return dict(docs=docs, calls=len(rankings) + 1, examined=len(set().union(*map(set, rankings))),
                    bridges=br)
