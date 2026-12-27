# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.4",
#   "rank-bm25==0.2.2",
#   "sentence-transformers==6.2.0",
#   "torch==2.15.0",
#   "transformers==5.22.1",
#   "matplotlib==3.11.2",
# ]
# ///
"""Round 3: typed_walk and typed_walk_top2 (deployable; design fixed in PLAN_round2.md before running).

Seed 13 test is POST-HOC; seeds 14/15 are "designed after seed-13 results, untuned".
Usage: uv run experiments/run_typed_walk.py --seed 13   (then --seed 14, --seed 15)
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, choices=[13, 14, 15], required=True)
args = ap.parse_args()
if args.seed != 13:
    os.environ["ORGKB_DATA"] = str(ROOT / "data" / "replicates" / f"seed{args.seed}")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from run_all import CONFIGS, RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, DATA, Corpus, load_jsonl, load_split  # noqa: E402
from src.flat import BM25, Dense, Hybrid  # noqa: E402
from src.metrics import bootstrap_indices, ci, score_question, summarize  # noqa: E402
from src.typed_oracle import gold_anchor  # noqa: E402
from src.typed_walk import TypedWalk  # noqa: E402

CMD = f"uv run experiments/run_typed_walk.py --seed {args.seed}"
SYSTEMS = {"typed_walk": 1, "typed_walk_top2": 2}
MH = ["multi_hop_2", "multi_hop_3"]
KS = [10, 20]
if args.seed == 13:
    MAIN = {"dev": "20261111_dev_main_r2", "test": "20261111_test_main"}
    TYPED = "20261111_posthoc_typed_graph_oracle"
    ORACLE_PS = ["p1.0", "p0.9", "p0.7", "p0.5"]
    rid_name = lambda split: ("posthoc_" if split == "test" else "") + f"{split}_typed_walk"  # noqa: E731
    label = lambda split: "POST-HOC (seed 13 test)" if split == "test" else "seed 13 dev (not used for tuning)"  # noqa: E731
else:
    p = f"20261111_rep_seed{args.seed}"
    MAIN = {"dev": f"{p}_dev_main", "test": f"{p}_test_main"}
    TYPED = f"{p}_typed_graph_oracle"
    ORACLE_PS = ["p1.0", "p0.7", "p0.5"]
    rid_name = lambda split: f"rep_seed{args.seed}_{split}_typed_walk"  # noqa: E731
    label = lambda split: f"seed {args.seed} {split}: designed after seed-13 results, untuned"  # noqa: E731


def anchor_ok(node, q):
    gold = gold_anchor(q)
    if isinstance(node, tuple):
        ref = node[1]
        return ref == gold or f"skill:{ref}" == gold or (gold.startswith("dec_") and q["query"]["anchor"] == gold)
    return node == gold


def interp(x, pts):
    """Linear interpolation of full support at bridge accuracy x over (bridge_exact, full_support) points."""
    pts = sorted(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x = min(max(x, xs[0]), xs[-1])
    return float(np.interp(x, xs, ys))


def main():
    assert (args.seed == 13 and DATA == ROOT / "data") or DATA == ROOT / "data" / "replicates" / f"seed{args.seed}"
    day = dt.date.today().strftime("%Y%m%d")
    cfg = json.loads((CONFIGS / "frozen.json").read_text())
    corpus = Corpus()
    bm25, dense = BM25(corpus), Dense(corpus)
    hybrid = Hybrid(bm25, dense, cfg["k_rrf"])
    systems = {n: TypedWalk(corpus, hybrid, beam=b) for n, b in SYSTEMS.items()}
    typed = json.loads((RESULTS / TYPED / "metrics.json").read_text())["curves"]
    for split in ("dev", "test"):
        qs = load_split(split)
        for q in qs[:3]:
            hybrid.scores(q["question"])
        ans_types = [q["type"] for q in qs if q["type"] in ANSWERABLE]
        bidx = bootstrap_indices(ans_types)
        metrics, pq = dict(label=label(split), split=split, data=str(DATA.relative_to(ROOT)), systems={}), {}
        for name, sysobj in systems.items():
            metrics["systems"][name] = {}
            for k in KS:
                rows = []
                for q in qs:
                    t0 = time.perf_counter()
                    out = sysobj.retrieve(q, k)
                    lat = (time.perf_counter() - t0) * 1000
                    ids = [corpus.ids[i] for i in out["docs"]]
                    row = dict(id=q["id"], type=q["type"], retrieved=ids, calls=out["calls"], examined=out["examined"],
                               latency_ms=lat, bridges=out["bridges"], candidates=out["candidates"],
                               parsed_steps=out["parsed_steps"])
                    if q["type"] != "unanswerable":
                        row.update(score_question(q, ids))
                    if q["type"] in MH:
                        gold = q["bridge_entities"]
                        anchor = sysobj.anchor(q)[0]
                        row.update(bridge_exact=out["bridges"] == gold,
                                   hop1_exact=bool(out["bridges"]) and out["bridges"][0] == gold[0],
                                   gold_in_candidates=len(out["candidates"]) == len(gold) and all(
                                       g in c for g, c in zip(gold, out["candidates"])),
                                   path_exact=out["parsed_steps"] == q["query"]["steps"],
                                   anchor_exact=anchor is not None and anchor_ok(anchor, q))
                    rows.append(row)
                pq[f"{name}_k{k}"] = rows
                m = summarize(rows)
                v = [r["full_support"] for r in rows if r["type"] in ANSWERABLE]
                for t in ANSWERABLE + ["overall"]:
                    m[t]["full_support_ci95"] = ci(v, bidx[t])
                m["bridges"] = {t: {key: float(np.mean([r[key] for r in rows if r["type"] == t]))
                                    for key in ("bridge_exact", "hop1_exact", "gold_in_candidates", "path_exact",
                                                "anchor_exact")} for t in MH}
                # paired differences vs frozen BM25 / hybrid on the same split and seed
                ar = [r for r in rows if r["type"] in ANSWERABLE]
                m["paired"] = {}
                for base in ("bm25", "hybrid"):
                    br = [r for r in load_jsonl(RESULTS / MAIN[split] / "per_question" / f"{base}_k{k}.jsonl")
                          if r["type"] in ANSWERABLE]
                    assert [r["id"] for r in br] == [r["id"] for r in ar]
                    d = np.array([x["full_support"] - y["full_support"] for x, y in zip(ar, br)])
                    m["paired"][f"{name}-{base}"] = {
                        t: dict(mean=float(d[[i for i, ty in enumerate(ans_types) if t == "overall" or ty == t]].mean()),
                                ci95=ci(d, bidx[t])) for t in ANSWERABLE + ["overall"]}
                # typed-graph oracle at matching bridge accuracy (test scope only; that run reports dev+test and test)
                if split == "test":
                    m["oracle_at_matching_bridge_accuracy"] = {}
                    for t in MH:
                        pts = [(typed[f"hybrid/parsed/{p}/k{k}"][f"{t}/test"]["bridge_exact"],
                                typed[f"hybrid/parsed/{p}/k{k}"][f"{t}/test"]["full_support"]) for p in ORACLE_PS]
                        x = m["bridges"][t]["bridge_exact"]
                        m["oracle_at_matching_bridge_accuracy"][t] = dict(
                            walk_bridge_exact=x, walk_full_support=m[t]["full_support"],
                            oracle_full_support_interpolated=interp(x, pts),
                            oracle_p1_full_support=typed[f"hybrid/parsed/p1.0/k{k}"][f"{t}/test"]["full_support"],
                            oracle_points=pts)
                metrics["systems"][name][f"k{k}"] = m
        rid = new_run_id(day, rid_name(split))
        out = RESULTS / rid
        (out / "per_question").mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(dict(
            label=label(split), seed=args.seed, split=split, systems=SYSTEMS, scorer="hybrid (frozen k_rrf)",
            merge="interleave (equal slots per hop; top2 interleaves candidates within a hop)", ks=KS,
            main_runs=MAIN, typed_oracle_run=TYPED, design="experiments/PLAN_round2.md, round 3"), indent=1))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        for n, rows in pq.items():
            with open(out / "per_question" / f"{n}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        s = metrics["systems"]
        log_run(rid, CMD, f"{label(split)}; typed_walk / typed_walk_top2 over the extracted co-mention graph "
                f"(no gold data), hybrid scorer, k in {{10,20}}",
                "; ".join(f"{n} k{k}: all={s[n][f'k{k}']['overall']['full_support']:.3f} "
                          f"MH2={s[n][f'k{k}']['multi_hop_2']['full_support']:.3f} "
                          f"MH3={s[n][f'k{k}']['multi_hop_3']['full_support']:.3f} "
                          f"bridge_exact MH2={s[n][f'k{k}']['bridges']['multi_hop_2']['bridge_exact']:.3f} "
                          f"MH3={s[n][f'k{k}']['bridges']['multi_hop_3']['bridge_exact']:.3f}"
                          for n in SYSTEMS for k in KS))
        print(rid)


if __name__ == "__main__":
    main()
