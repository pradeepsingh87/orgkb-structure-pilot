# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Export the organizational entity directory -> <out>/directory/entities.jsonl.

Only names, entity types, and officially known aliases are exported (what an HR/project registry would
list). No relations: no managers, team membership, ownership, leads, or skills. Informal team nicknames
used in chat (for example "the platform folks") are deliberately NOT in the directory.
"""
import argparse
import json
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (unused; kept for pipeline uniformity)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    w = json.loads((out / "world" / "world.json").read_text())
    if w.get("seed") != args.seed:
        raise SystemExit(f"world seed {w.get('seed')} != --seed {args.seed}")
    rows = []
    for p in w["people"]:
        aliases = [p["first"]] + ([p["nickname"]] if p["nickname"] else [])
        rows.append(dict(id=p["id"], type="person", name=p["name"], aliases=aliases))
    for t in w["teams"]:
        rows.append(dict(id=t["id"], type="team", name=t["name"], aliases=[t["short"], f"{t['short']} team"]))
    for d in w["departments"]:
        rows.append(dict(id=d["id"], type="department", name=d["name"], aliases=d["aliases"]))
    for pr in w["projects"]:
        rows.append(dict(id=pr["id"], type="project", name=pr["name"], aliases=[f"Project {pr['name']}"]))
    path = out / "directory" / "entities.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["id"])))
    print(f"directory: {len(rows)} entities -> {path}")


if __name__ == "__main__":
    main()
