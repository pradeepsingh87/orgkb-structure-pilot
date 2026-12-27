"""Shared loading and entity linking. Reads only corpus/, directory/, kg/ and eval/splits/ (never world/)."""
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# ORGKB_DATA selects a replicate corpus (e.g. data/replicates/seed14); it must be set before this module is imported.
DATA = Path(os.environ.get("ORGKB_DATA", ROOT / "data"))
EXP = ROOT / "experiments"
ANSWERABLE = ["single_hop", "multi_hop_2", "multi_hop_3", "aggregation"]


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Gazetteer:
    """Same matcher as data/scripts/build_graph.py: case-insensitive, word boundaries, leftmost-longest."""

    def __init__(self, directory):
        owners = defaultdict(set)
        for e in directory:
            for alias in [e["name"]] + e["aliases"]:
                owners[alias.lower()].add(e["id"])
        self.alias_to_id = {a: next(iter(ids)) for a, ids in owners.items() if len(ids) == 1}
        alternation = "|".join(re.escape(a) for a in sorted(self.alias_to_id, key=len, reverse=True))
        self.pattern = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", re.IGNORECASE)

    def link(self, text):
        out = []
        for m in self.pattern.finditer(text):
            eid = self.alias_to_id[m.group(0).lower()]
            if eid not in out:
                out.append(eid)
        return out


class Corpus:
    def __init__(self):
        self.docs = load_jsonl(DATA / "corpus" / "docs.jsonl")
        self.ids = [d["id"] for d in self.docs]
        self.idx = {d: i for i, d in enumerate(self.ids)}
        self.texts = [d["title"] + "\n" + d["text"] for d in self.docs]
        self.lower = [t.lower() for t in self.texts]
        self.directory = load_jsonl(DATA / "directory" / "entities.jsonl")
        self.names = {e["id"]: e["name"] for e in self.directory}
        self.gazetteer = Gazetteer(self.directory)
        self.doc_ents, self.doc_counts = {}, {}
        self.ent_docs = defaultdict(set)
        for m in load_jsonl(DATA / "kg" / "mentions.jsonl"):
            i = self.idx[m["doc_id"]]
            self.doc_ents[i] = m["entity_ids"]
            self.doc_counts[i] = m["counts"]
            for e in m["entity_ids"]:
                self.ent_docs[e].add(i)
        n = len(self.docs)
        self.idf = {e: math.log((n + 1) / (len(ds) + 1)) + 1 for e, ds in self.ent_docs.items()}
        self.edges = defaultdict(dict)
        for r in load_jsonl(DATA / "kg" / "relations.jsonl"):
            self.edges[r["source"]][r["target"]] = r["weight"]
            self.edges[r["target"]][r["source"]] = r["weight"]

    def ref_docs(self, refs):
        out = set()
        for r in refs:
            r = r.lower()
            out |= {i for i, t in enumerate(self.lower) if r in t}
        return out


def load_split(name):
    return load_jsonl(DATA / "eval" / "splits" / f"{name}.jsonl")
