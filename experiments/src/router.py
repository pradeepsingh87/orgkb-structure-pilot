"""Surface-cue question-type classifier and router. Never reads the gold `type` field."""
import re

AGG_CUES = [
    r"^\s*list\b", r"\bwho are\b", r"\bwhich people\b", r"\beveryone\b", r"\bhow many\b", r"\ball (the )?\w+s\b",
    r"\b(what|which) (projects|teams|people|incidents|members|persons)\b", r"\bincidents\b",
]
MULTI_CUES = [
    r"'s (manager|team|lead|upstream|reporter|owning|project)\b",  # nested possessive
    r"\bthe (team|project|person|people|department) (that|who|which|responsible|affected|of|leading|owning)\b",
    r"\bthe (reporter|lead|manager|owner|resolver) of\b",
    r"\bthe [A-Z]\w+ lead\b",  # "the Quartz lead"
    r"\bwhoever\b", r"\bskip-level\b", r"\bthat project's\b", r";",
    r"\b(expert|go-to person)\b.*\b(team|department)\b", r"\b(team|department)\b.*\b(expert|go-to person)\b",
]


def classify(question):
    q = question.strip()
    if any(re.search(p, q, re.IGNORECASE) for p in AGG_CUES):
        return "aggregation"
    if any(re.search(p, q) if "[A-Z]" in p else re.search(p, q, re.IGNORECASE) for p in MULTI_CUES):
        return "multi_hop"
    return "single_hop"


def coarse(gold_type):
    return "multi_hop" if gold_type.startswith("multi_hop") else gold_type


class Router:
    def __init__(self, systems, mapping, oracle=False):
        self.systems, self.mapping, self.oracle = systems, mapping, oracle

    def retrieve(self, q, k):
        if self.oracle:
            label = coarse(q["type"]) if q["type"] != "unanswerable" else classify(q["question"])
        else:
            label = classify(q["question"])
        name = self.mapping[label]
        out = dict(self.systems[name].retrieve(q, k))
        out.update(route=label, routed_to=name)
        return out
