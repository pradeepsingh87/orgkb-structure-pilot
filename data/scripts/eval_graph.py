# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Evaluate the extracted graph against the ground-truth world (evaluation only; may read data/world).

1. Mention precision/recall: extracted (doc, entity) pairs vs the entities the generator actually named in
   each document (doc_facts "entities", i.e. surface mentions incl. informal aliases).
2. Fact-entity recall: share of entities involved in the facts a document expresses that were extracted
   (indirect references such as "the Heron lead" are counted as misses by design).
3. Edge quality: co-mention edges vs ground-truth relation pairs between directory entities.
Writes <out>/kg/extraction_quality.json.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]
RELATION_TYPES = {"reports_to", "member_of", "leads_team", "team_in_dept", "heads_dept", "owns_project",
                  "leads_project", "project_member", "depends_on", "decision_by"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (checked against world.seed)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=round(p, 4), recall=round(r, 4), f1=round(2 * p * r / (p + r), 4) if p + r else 0.0, tp=tp, fp=fp, fn=fn)


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    world = json.loads((out / "world" / "world.json").read_text())
    if world.get("seed") != args.seed:
        raise SystemExit(f"world seed {world.get('seed')} != --seed {args.seed}")
    facts = {f["id"]: f for f in world["facts"]}
    gold = {r["doc_id"]: r for r in load(out / "world" / "doc_facts.jsonl")}
    pred = {r["doc_id"]: set(r["entity_ids"]) for r in load(out / "kg" / "mentions.jsonl")}
    etype = {e["id"]: e["type"] for e in load(out / "directory" / "entities.jsonl")}

    counts = defaultdict(lambda: [0, 0, 0])
    fact_hit = {"direct": [0, 0], "indirect": [0, 0]}
    for doc_id, g in gold.items():
        gs, ps = set(g["entities"]), pred[doc_id]
        for e in gs | ps:
            k = 0 if e in gs and e in ps else 1 if e in ps else 2
            counts["all"][k] += 1
            counts[etype[e]][k] += 1
        for kind, fids in [("direct", g["facts"]), ("indirect", [x["fact"] for x in g["indirect"]])]:
            ents = {e for fid in fids for e in facts[fid]["entities"]}
            fact_hit[kind][0] += len(ents & ps)
            fact_hit[kind][1] += len(ents)

    true_pairs = {frozenset(f["entities"]) for f in world["facts"] if f["type"] in RELATION_TYPES and len(set(f["entities"])) == 2}
    rels = load(out / "kg" / "relations.jsonl")
    edge_quality = {}
    for min_w in (1, 2, 3):
        edges = {frozenset((r["source"], r["target"])) for r in rels if r["weight"] >= min_w}
        tp = len(edges & true_pairs)
        edge_quality[f"weight>={min_w}"] = dict(prf(tp, len(edges) - tp, len(true_pairs) - tp), n_edges=len(edges))

    result = dict(
        mention={k: prf(*v) for k, v in sorted(counts.items())},
        fact_entity_recall={k: round(h / n, 4) if n else None for k, (h, n) in fact_hit.items()},
        edges=edge_quality, n_true_relation_pairs=len(true_pairs),
    )
    (out / "kg" / "extraction_quality.json").write_text(json.dumps(result, indent=1))
    m = result["mention"]
    print("| scope | precision | recall | F1 |\n|---|---|---|---|")
    for k in ["all", "person", "team", "department", "project"]:
        print(f"| mentions: {k} | {m[k]['precision']:.3f} | {m[k]['recall']:.3f} | {m[k]['f1']:.3f} |")
    for k, e in result["edges"].items():
        print(f"| edges {k} ({e['n_edges']}) vs {len(true_pairs)} true pairs | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} |")
    print(f"fact-entity recall: {result['fact_entity_recall']}")


if __name__ == "__main__":
    main()
