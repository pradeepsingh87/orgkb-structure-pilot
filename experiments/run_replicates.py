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
"""Held-out replication on data/replicates/seed{14,15} with the seed-13 frozen configuration (no re-tuning).

Usage: uv run experiments/run_replicates.py --seed 14
       uv run experiments/run_replicates.py --seed 15
       uv run experiments/aggregate_seeds.py          (afterwards: cross-seed table and claim checks)
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, choices=[14, 15], required=True)
args = ap.parse_args()
os.environ["ORGKB_DATA"] = str(ROOT / "data" / "replicates" / f"seed{args.seed}")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_round2  # noqa: E402
from run_all import CachedScorer, CONFIGS, SYSTEMS, evaluate, headline_eval, log_run, new_run_id  # noqa: E402
from src.common import DATA, Corpus  # noqa: E402
from src.flat import BM25, Dense, Hybrid  # noqa: E402

CMD = f"uv run experiments/run_replicates.py --seed {args.seed}"
run_round2.CMD = CMD
TAG = f"HELD-OUT REPLICATION seed {args.seed} "
CONDITIONS = [("p1.0", 1.0, 0.0), ("p0.7", 0.7, 0.0), ("p0.5", 0.5, 0.0)]


def main():
    assert DATA == ROOT / "data" / "replicates" / f"seed{args.seed}", DATA
    day = dt.date.today().strftime("%Y%m%d")
    prefix = f"rep_seed{args.seed}"
    cfg = json.loads((CONFIGS / "frozen.json").read_text())
    corpus = Corpus()
    bm25, dense = BM25(corpus), Dense(corpus)
    hybrid = Hybrid(bm25, dense, cfg["k_rrf"])
    print(f"seed {args.seed}: {len(corpus.ids)} docs from {DATA}")

    main_runs = {}
    for split in ("dev", "test"):
        rid = new_run_id(day, f"{prefix}_{split}_main")
        m = evaluate(split, cfg, corpus, bm25, dense, rid)
        log_run(rid, CMD, f"{TAG}frozen.json (seed 13, no re-tuning) on {split}, all round-1 systems, k in {{5,10,20}}",
                headline_eval(m, SYSTEMS) + f"; router classifier acc={m['router_classifier']['accuracy']:.3f}")
        main_runs[split] = rid

    run_round2.new_systems(corpus, bm25, dense, cfg, day, prefix=prefix, tag=TAG, main_runs=main_runs)
    run_round2.graph_local_nocap(corpus, hybrid, cfg, day, prefix=prefix, tag=TAG)
    run_round2.typed_graph_oracle(corpus, dict(hybrid=CachedScorer(hybrid), bm25=CachedScorer(bm25)), day,
                                  conditions=CONDITIONS, run_name=f"{prefix}_typed_graph_oracle",
                                  main_runs=main_runs, tag=TAG.strip())
    run_round2.oracle_bridge_merges(corpus, hybrid, day, prefix=prefix, tag=TAG)


if __name__ == "__main__":
    main()
