# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Validate OrgKB: counts, schema, fact coverage, and the graph-leakage guarantee."""
import argparse
import ast
import filecmp
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]
DOC_TYPES = {"email", "meeting_notes", "chat_post", "status_report", "incident_report", "wiki_page", "announcement"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (checked against world.seed)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    return cond


def main(argv=None):
    args = parse_args(argv)
    data = args.out.resolve()
    w = json.loads((data / "world" / "world.json").read_text())
    docs = load(data / "corpus" / "docs.jsonl")
    doc_facts = load(data / "world" / "doc_facts.jsonl")
    directory = load(data / "directory" / "entities.jsonl")
    ids = {d["id"] for d in docs}
    fact_ids = {f["id"] for f in w["facts"]}
    words = [len(d["text"].split()) for d in docs]
    direct = Counter(f for r in doc_facts for f in r["facts"])
    ok = [
        check(w.get("seed") == args.seed, f"world.seed == {args.seed}"),
        check(len(w["people"]) == 60 and len(w["teams"]) == 8 and len(w["departments"]) == 3, "world: 60 people, 8 teams, 3 departments"),
        check(len(w["projects"]) == 15 and len(w["decisions"]) == 25 and len(w["incidents"]) == 12, "world: 15 projects, 25 decisions, 12 incidents"),
        check(all(p["manager"] for p in w["people"] if p["role"] != "ceo"), "every non-CEO person has a manager"),
        check(400 <= len(docs) <= 600, f"{len(docs)} documents (400-600)"),
        check(len(ids) == len(docs), "document ids unique"),
        check(min(words) >= 60 and max(words) <= 250, f"word counts in [60, 250] (min {min(words)}, max {max(words)})"),
        check({d["type"] for d in docs} == DOC_TYPES, "all 7 document types present"),
        check(all(d["source"] == "synthetic-orgkb" and d["created_by"] == "template-generator-v1" for d in docs), "provenance fields set"),
        check(all(set(d) >= {"id", "type", "title", "text", "date", "author"} for d in docs), "required fields present"),
        check({r["doc_id"] for r in doc_facts} == ids, "doc_facts doc_ids match corpus exactly"),
        check(all(f in fact_ids for r in doc_facts for f in r["facts"] + [x["fact"] for x in r["indirect"]]), "doc_facts fact ids exist in world"),
        check(set(direct) == fact_ids, f"every fact stated directly in >=1 document ({len(direct)}/{len(fact_ids)})"),
        check(all(set(e) == {"id", "type", "name", "aliases"} for e in directory), "directory has no relation fields"),
    ]
    from make_corpus import TPL
    ok.append(check(all(len(v) >= 4 for v in TPL.values()), "at least 4 templates per fact type"))

    src = (Path(__file__).resolve().parent / "build_graph.py").read_text()
    imports = {n.names[0].name if isinstance(n, ast.Import) else n.module for n in ast.walk(ast.parse(src))
               if isinstance(n, (ast.Import, ast.ImportFrom))}
    ok.append(check("world" not in src and not imports & {"make_world", "make_corpus", "make_directory", "eval_graph"},
                    f"build_graph.py never mentions 'world' or imports generator code (imports: {sorted(imports)})"))
    with tempfile.TemporaryDirectory() as tmp:  # rebuild with ONLY corpus + directory present
        sandbox = Path(tmp) / "data"
        for sub in ("corpus", "directory"):
            shutil.copytree(data / sub, sandbox / sub)
        (sandbox / "scripts").mkdir()
        shutil.copy(Path(__file__).resolve().parent / "build_graph.py", sandbox / "scripts")
        subprocess.run([sys.executable, str(sandbox / "scripts" / "build_graph.py"), "--out", str(sandbox)],
                       check=True, capture_output=True)
        same = all(filecmp.cmp(sandbox / "kg" / f, data / "kg" / f, shallow=False)
                   for f in ("entities.jsonl", "relations.jsonl", "mentions.jsonl"))
    ok.append(check(same, "graph rebuilt in a sandbox without ground-truth folder is byte-identical"))

    print(f"\ndoc types: {dict(sorted(Counter(d['type'] for d in docs).items()))}")
    print(f"facts by number of documents stating them directly: {dict(sorted(Counter(direct.values()).items()))}")
    print(f"indirect fact expressions: {sum(len(r['indirect']) for r in doc_facts)}; docs with no fact: "
          f"{sum(1 for r in doc_facts if not r['facts'])}; words mean {sum(words) / len(words):.0f}")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
