# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Validate OrgKB-QA against the world model and corpus.

  uv run data/eval/validate_eval.py [--spot N]
  uv run data/eval/validate_eval.py --data data/replicates/seed14 --eval data/replicates/seed14/eval --seed 14 --spot 10

Independent of make_eval.py (re-implements query execution). Exits non-zero on any hard failure.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parent.parent
TARGETS = {"single_hop": 60, "multi_hop_2": 60, "multi_hop_3": 40, "aggregation": 50, "unanswerable": 30}
HOPS = {"single_hop": 1, "multi_hop_2": 2, "multi_hop_3": 3}
FIELDS = ["id", "question", "answer", "type", "hops", "fact_ids", "evidence_groups", "evidence_doc_ids", "evidence_spans",
          "seed_entities", "difficulty", "created_by"]

load = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Validate OrgKB-QA against a world model and corpus.")
    p.add_argument("--seed", type=int, default=13, help="Spot-check RNG seed (default: 13).")
    p.add_argument("--data", type=Path, default=None,
                   help="Input root with world/, corpus/, directory/ (default: data/).")
    p.add_argument("--eval", "--out", dest="eval", type=Path, default=None,
                   help="Eval directory with questions.jsonl and splits/ (default: <data>/eval).")
    p.add_argument("--spot", type=int, default=0, nargs="?", const=24,
                   help="Print a stratified spot-check sample of N questions (default const: 24).")
    return p.parse_args(argv)


def has(text, form):
    return re.search(r"(?<!\w)" + re.escape(form) + r"(?!\w)", text, re.I) is not None


def validate(data: Path, eval_dir: Path, seed: int, spot: int) -> int:
    W = json.loads((data / "world/world.json").read_text())
    DOCS = {d["id"]: d for d in load(data / "corpus/docs.jsonl")}
    DF = {r["doc_id"]: r for r in load(data / "world/doc_facts.jsonl")}
    DIR = {e["id"]: e for e in load(data / "directory/entities.jsonl")}
    F = {f["id"]: f for f in W["facts"]}
    Q = load(eval_dir / "questions.jsonl")
    DEV, TEST = load(eval_dir / "splits/dev.jsonl"), load(eval_dir / "splits/test.jsonl")

    NAMES = {}
    for p in W["people"]:
        NAMES[p["id"]] = p["name"]
    for k in ("teams", "departments", "projects"):
        for e in W[k]:
            NAMES[e["id"]] = e["name"]
    DIRECT = defaultdict(set)
    for r in DF.values():
        for fid in r["facts"]:
            DIRECT[fid].add(r["doc_id"])
    SURF = defaultdict(list)
    for p in W["people"]:
        SURF[p["id"]] = [p["name"], p["first"]] + ([p["nickname"]] if p["nickname"] else [])
    for t in W["teams"]:
        SURF[t["id"]] = [t["name"], t["short"], *t["informal"]]
    for d in W["departments"]:
        SURF[d["id"]] = [d["name"], *d["aliases"]]
    for p in W["projects"]:
        SURF[p["id"]] = [p["name"]]
    DEC = {d["id"]: d for d in W["decisions"]}
    MTG = {m["id"]: m for m in W["meetings"]}

    fails, warns = defaultdict(list), defaultdict(list)

    def dir_forms(eid):
        return [DIR[eid]["name"], *DIR[eid]["aliases"]]

    def run(anchor, steps):
        frontier, used = {anchor}, []
        for rel, direction in steps:
            nxt, hit = set(), []
            for f in W["facts"]:
                if f["type"] == rel:
                    a, b = (f["s"], f["o"]) if direction == "fwd" else (f["o"], f["s"])
                    if a in frontier:
                        nxt.add(b); hit.append(f["id"])
            frontier = nxt; used.append(sorted(hit))
        return frontier, used

    def endpoint_forms(x):
        if x in SURF: return SURF[x]
        if x in DEC: return [p.strip() for p in DEC[x]["text"].split("{P}") if p.strip()]
        if x in MTG: return [MTG[x]["title"]]
        return [x]

    def premise_ok(pr, q):
        k = pr["kind"]
        if k == "project_without_incident":
            return all(i["project"] != pr["project"] for i in W["incidents"])
        if k in ("project_dependency_none", "project_dependency_none_2hop"):
            return not next(p for p in W["projects"] if p["id"] == pr["project"])["depends_on"]
        if k == "person_without_team":
            return not any(f["type"] == "member_of" and f["s"] == pr["person"] for f in W["facts"])
        if k == "person_without_manager":
            return not any(f["type"] == "reports_to" and f["s"] == pr["person"] for f in W["facts"])
        if k == "unknown_incident":
            return all(i["id"] != pr["incident"] for i in W["incidents"]) and not any(pr["incident"] in d["text"] for d in DOCS.values())
        if k == "unknown_skill":
            s = pr["skill"].lower()
            return all(s not in [x.lower() for x in p["skills"]] for p in W["people"]) and \
                not any(s in (d["title"] + " " + d["text"]).lower() for d in DOCS.values())
        if k == "decision_swap":
            return not any(d["text"] == pr["action_template"] and d["project"] == pr["project"] for d in W["decisions"])
        return False

    # ---------------------------------------------------------------- per-question checks
    for q in Q:
        i = q["id"]
        miss = [f for f in FIELDS if f not in q]
        if miss: fails["schema"].append(f"{i}: missing {miss}")
        if q["created_by"] != "template-qgen-v1": fails["schema"].append(f"{i}: created_by")
        docs_ref = [d for g in q["evidence_groups"] for d in g] + q["evidence_doc_ids"] + \
            [s["doc_id"] for s in q["evidence_spans"]] + [x["doc_id"] for x in q.get("indirect_evidence", [])]
        for d in docs_ref:
            if d not in DOCS: fails["doc_exists"].append(f"{i}: {d}")
        for s in q["seed_entities"]:
            if s not in DIR: fails["seed_in_directory"].append(f"{i}: {s}")
            elif not any(has(q["question"], f) for f in dir_forms(s)): fails["seed_named"].append(f"{i}: {s}")

        if q["type"] == "unanswerable":
            if q["answer"] != "UNANSWERABLE" or q["evidence_groups"] or q["fact_ids"] or q["evidence_doc_ids"]:
                fails["unanswerable_shape"].append(i)
            ans, _ = run(q["query"]["anchor"], q["query"]["steps"])
            if ans: fails["unanswerable_world"].append(f"{i}: query returns {ans}")
            if not premise_ok(q["premise"], q): fails["unanswerable_world"].append(f"{i}: premise {q['premise']}")
            continue

        ans, used = run(q["query"]["anchor"], q["query"]["steps"])
        exec_facts = [f for step in used for f in step]
        if exec_facts != q["fact_ids"]: fails["fact_chain"].append(f"{i}: {exec_facts} != {q['fact_ids']}")
        if q["type"] == "aggregation":
            if sorted(NAMES.get(a, a) for a in ans) != sorted(q["answer"]) or len(ans) < 2:
                fails["answer_world"].append(f"{i}: {sorted(ans)}")
            if len(q["evidence_groups"]) > 8: fails["agg_cap"].append(i)
        else:
            if any(len(s) != 1 for s in used) or len(ans) != 1 or NAMES.get(next(iter(ans)), next(iter(ans))) != q["answer"]:
                fails["answer_world"].append(f"{i}: {ans} vs {q['answer']}")
            if q["hops"] != HOPS[q["type"]] or len(q["fact_ids"]) != HOPS[q["type"]]:
                fails["hops"].append(i)
            for a, b in zip(q["fact_ids"], q["fact_ids"][1:]):
                if not ({F[a]["s"], F[a]["o"]} & {F[b]["s"], F[b]["o"]}): fails["fact_chain"].append(f"{i}: {a}-{b} disconnected")

        if len(q["evidence_groups"]) != len(q["fact_ids"]): fails["groups"].append(f"{i}: group count")
        for fid, g in zip(q["fact_ids"], q["evidence_groups"]):
            if not g: fails["groups"].append(f"{i}: empty group {fid}")
            for d in g:
                if fid not in DF[d]["facts"]: fails["groups"].append(f"{i}: {d} lacks {fid}")
            if set(g) != DIRECT[fid]: fails["groups"].append(f"{i}: incomplete group {fid}")
        if set(q["evidence_doc_ids"]) != {d for g in q["evidence_groups"] for d in g}: fails["groups"].append(f"{i}: evidence_doc_ids")

        for s in q["evidence_spans"]:
            f, doc = F[s["fact_id"]], DOCS[s["doc_id"]]
            if not s["span"] or s["span"] not in doc["title"] + "\n" + doc["text"]:
                fails["span"].append(f"{i}: {s['doc_id']} {s['fact_id']} span missing"); continue
            sides = [endpoint_forms(f["s"]), endpoint_forms(f["o"])]
            if f["type"] == "decision_meeting": sides = sides[:1]
            if not all(any(has(s["span"], x) for x in side) for side in sides):
                fails["span"].append(f"{i}: {s['doc_id']} {s['fact_id']} span lacks an endpoint")

        for a in (q["answer"] if isinstance(q["answer"], list) else [q["answer"]]):
            if has(q["question"], a): fails["answer_in_question"].append(f"{i}: {a}")
        for b in q.get("bridge_entities", []):
            if b in q["seed_entities"]: fails["bridge_in_seeds"].append(f"{i}: {b}")
            if b in DIR:
                for form in dir_forms(b):
                    if has(q["question"], form): fails["bridge_named"].append(f"{i}: {b} via '{form}'")
        if q["type"].startswith("multi_hop") and len(q["bridge_entities"]) != q["hops"] - 1:
            fails["bridges"].append(f"{i}: {q['bridge_entities']}")

    # ---------------------------------------------------------------- set-level checks
    ids = [q["id"] for q in Q]
    if len(set(ids)) != len(ids): fails["dup_id"].append("duplicate ids")
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
    texts = Counter(" ".join(norm(q["question"])) for q in Q)
    fails["dup_question"] += [t for t, c in texts.items() if c > 1]
    chains = Counter((q["type"], tuple(q["fact_ids"])) for q in Q if q["fact_ids"])
    fails["dup_fact_chain"] += [str(k) for k, c in chains.items() if c > 1]
    near = []
    for a, b in combinations(Q, 2):
        ta, tb = set(norm(a["question"])), set(norm(b["question"]))
        if a["type"] == b["type"] and a["answer"] == b["answer"] and len(ta & tb) / len(ta | tb) >= 0.8:
            near.append((a["id"], b["id"], a["question"], b["question"]))
    fails["near_duplicate"] += [f"{x[0]}~{x[1]}" for x in near if x[2] == x[3]]
    warns["near_duplicate_same_answer_jaccard>=0.8"] += [f"{a} ~ {b}: '{qa}' / '{qb}'" for a, b, qa, qb in near]

    dist = Counter(q["type"] for q in Q)
    for t, n in TARGETS.items():
        if dist[t] != n: fails["distribution"].append(f"{t}: {dist[t]} != {n}")
    dev_ids, test_ids = {q["id"] for q in DEV}, {q["id"] for q in TEST}
    if dev_ids & test_ids or dev_ids | test_ids != set(ids): fails["splits"].append("dev/test not a partition")
    split_rows = {}
    for t in TARGETS:
        nd = sum(q["type"] == t for q in DEV); nt = sum(q["type"] == t for q in TEST)
        split_rows[t] = (nd, nt)
        if abs(nd - 0.3 * (nd + nt)) > 1: fails["splits"].append(f"{t}: dev {nd}/{nd + nt}")
    byid = {q["id"]: q for q in Q}
    if any(byid[r["id"]] != r for r in DEV + TEST): fails["splits"].append("split rows differ from questions.jsonl")

    # ---------------------------------------------------------------- report
    print(f"seed {seed}; data {data}; eval {eval_dir}")
    print(f"questions: {len(Q)}   dev: {len(DEV)}   test: {len(TEST)}")
    print(f"{'type':14s} {'total':>5s} {'dev':>4s} {'test':>4s}  difficulty")
    for t in TARGETS:
        diffs = Counter(q["difficulty"] for q in Q if q["type"] == t)
        print(f"{t:14s} {dist[t]:5d} {split_rows[t][0]:4d} {split_rows[t][1]:4d}  {dict(sorted(diffs.items()))}")
    mh = [f for q in Q if q["type"].startswith("multi_hop") for f in q["fact_ids"]]
    ind = {x["fact_id"] for q in Q for x in q.get("indirect_evidence", [])}
    if mh:
        print(f"multi-hop facts: {len(mh)}; indirect-only: {sum(not DIRECT[f] for f in mh)}; "
              f"also stated indirectly somewhere: {sum(f in ind for f in mh)} ({sum(f in ind for f in mh) / len(mh):.1%})")
    single_doc = sum(min(len(g) for g in q["evidence_groups"]) == 1 for q in Q if q["evidence_groups"])
    print(f"answerable questions with at least one single-document evidence group: {single_doc} / {sum(bool(q['evidence_groups']) for q in Q)}")
    agg = [q for q in Q if q["type"] == "aggregation"]
    if agg:
        print(f"aggregation groups: max {max(len(q['evidence_groups']) for q in agg)}; "
              f"questions without seed_entities (incident / skill anchored): {sum(not q['seed_entities'] for q in Q)}")
    checks = ["schema", "doc_exists", "seed_in_directory", "seed_named", "answer_world", "fact_chain", "hops", "groups", "agg_cap",
              "span", "answer_in_question", "bridge_named", "bridge_in_seeds", "bridges", "unanswerable_shape", "unanswerable_world",
              "dup_id", "dup_question", "dup_fact_chain", "near_duplicate", "distribution", "splits"]
    for c in checks:
        print(f"  [{'FAIL' if fails[c] else 'ok  '}] {c}" + (f": {len(fails[c])} -> {fails[c][:5]}" if fails[c] else ""))
    for c, v in warns.items():
        print(f"  [warn] {c}: {len(v)}" + "".join(f"\n         {x}" for x in v[:10]))

    if spot:
        # Prefer 2 per type when N=10; otherwise scale to cover all types.
        per_type = max(1, spot // len(TARGETS))
        leftovers = spot - per_type * len(TARGETS)
        counts = {t: per_type + (1 if i < leftovers else 0) for i, t in enumerate(TARGETS)}
        rng = random.Random(seed)
        picks = []
        for t, k in counts.items():
            pool = [q for q in Q if q["type"] == t]
            picks += rng.sample(pool, min(k, len(pool)))
        for q in picks:
            print("\n" + "=" * 100 + f"\n{q['id']} [{q['type']}] {q['question']}\n  answer: {q['answer']}   seeds: {q['seed_entities']} {q.get('seed_refs')}"
                  f"   bridges: {q.get('bridge_entities')}")
            for fid, g in zip(q["fact_ids"], q["evidence_groups"]):
                f = F[fid]
                d = g[0]
                span = next(s["span"] for s in q["evidence_spans"] if s["fact_id"] == fid and s["doc_id"] == d)
                print(f"  {fid} {f['type']}({NAMES.get(f['s'], f['s'])} -> {NAMES.get(f['o'], f['o'])})  docs={g}\n     {d}: {span}")
            if q["type"] == "unanswerable":
                print(f"  premise: {q['premise']}")

    return 1 if any(fails[c] for c in checks) else 0


def main(argv=None):
    args = parse_args(argv)
    data = (args.data or DEFAULT_DATA).resolve()
    eval_dir = (args.eval or (data / "eval")).resolve()
    raise SystemExit(validate(data, eval_dir, args.seed, args.spot or 0))


if __name__ == "__main__":
    main()
