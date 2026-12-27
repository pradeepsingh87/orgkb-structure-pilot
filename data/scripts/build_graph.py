# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the extracted OrgKB graph from document text only.

Inputs (the only files this script reads): <out>/corpus/docs.jsonl and <out>/directory/entities.jsonl.
Mentions: case-insensitive gazetteer matching of directory names and aliases at word boundaries,
leftmost-longest and non-overlapping (so "Product & Design" is not also read as "Design").
Edges: undirected co-mention of two entities in the same document, weight = number of documents.
Outputs: <out>/kg/entities.jsonl, <out>/kg/relations.jsonl, <out>/kg/mentions.jsonl.
"""
import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (unused; kept for pipeline uniformity)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    directory = load(out / "directory" / "entities.jsonl")
    docs = load(out / "corpus" / "docs.jsonl")

    owners = defaultdict(set)
    for e in directory:
        for alias in [e["name"]] + e["aliases"]:
            owners[alias.lower()].add(e["id"])
    ambiguous = sorted(a for a, ids in owners.items() if len(ids) > 1)
    alias_to_id = {a: next(iter(ids)) for a, ids in owners.items() if len(ids) == 1}
    alternation = "|".join(re.escape(a) for a in sorted(alias_to_id, key=len, reverse=True))
    pattern = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", re.IGNORECASE)

    mentions, doc_freq, mention_count = [], Counter(), Counter()
    edges = defaultdict(list)
    for d in docs:
        counts = Counter(alias_to_id[m.group(0).lower()] for m in pattern.finditer(d["title"] + "\n" + d["text"]))
        ids = sorted(counts)
        mentions.append(dict(doc_id=d["id"], entity_ids=ids, counts=dict(sorted(counts.items()))))
        doc_freq.update(ids)
        mention_count.update(counts)
        for a, b in itertools.combinations(ids, 2):
            edges[(a, b)].append(d["id"])

    kg = out / "kg"
    kg.mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        (kg / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    write("mentions.jsonl", mentions)
    write("entities.jsonl", [dict(id=e["id"], type=e["type"], name=e["name"], doc_freq=doc_freq[e["id"]],
                                  mention_count=mention_count[e["id"]]) for e in directory])
    write("relations.jsonl", [dict(source=a, target=b, type="co_mention", weight=len(ids), doc_ids=ids)
                              for (a, b), ids in sorted(edges.items())])
    print(f"graph: {sum(1 for e in directory if doc_freq[e['id']])} entity nodes, {len(edges)} co-mention edges, "
          f"{sum(len(m['entity_ids']) for m in mentions)} doc-entity mentions, {len(ambiguous)} ambiguous aliases dropped -> {kg}")


if __name__ == "__main__":
    main()
