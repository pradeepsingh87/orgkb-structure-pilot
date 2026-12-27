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
"""Supplementary mechanism analysis for frozen agentic_iter on multi_hop_2 (dev and test, k=10).

For each question: was the gold bridge among the step-1 new entities; rank of the best hop-2 evidence document
in the step-2 ranking (question + all new entity names) versus question + bridge name only; and whether hop-2
evidence survived the merge into the final top 10. Uses gold bridge_entities for analysis only.

Usage: uv run experiments/analysis_bridge_ranks.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.agentic import AgenticIter  # noqa: E402
from src.common import EXP, Corpus, load_split  # noqa: E402
from src.flat import BM25, Dense, Hybrid, ranking  # noqa: E402


def main():
    corpus = Corpus()
    hybrid = Hybrid(BM25(corpus), Dense(corpus))
    cfg = json.loads((EXP / "configs" / "frozen.json").read_text())["agentic_iter"]
    ag = AgenticIter(corpus, hybrid, **cfg)
    rows, summary = [], {}
    for split in ("dev", "test"):
        for q in [x for x in load_split(split) if x["type"] == "multi_hop_2"]:
            o = ag.retrieve(q, 10)
            br = q["bridge_entities"][0]
            g2 = {corpus.idx[d] for d in q["evidence_groups"][1]}
            new1 = o["trace"][0]["new_entities"]
            row = dict(split=split, id=q["id"], template=q["template"], bridge_found_step1=br in new1,
                       full_support=float(all(set(o["docs"]) & {corpus.idx[d] for d in g} for g in q["evidence_groups"])))
            if br in new1:
                r2 = [int(i) for i in ranking(hybrid.scores(o["trace"][1]["query"]))]
                rb = [int(i) for i in ranking(hybrid.scores(q["question"] + " " + corpus.names.get(br, br)))]
                row.update(bridge_position=new1.index(br), n_new=len(new1),
                           hop2_rank_step2_query=min(r2.index(d) for d in g2) + 1,
                           hop2_rank_bridge_only_query=min(rb.index(d) for d in g2) + 1,
                           hop2_in_final=bool(set(o["docs"]) & g2))
            rows.append(row)
        rs = [r for r in rows if r["split"] == split]
        found = [r for r in rs if r["bridge_found_step1"]]
        summary[split] = dict(
            n=len(rs), bridge_found_step1=len(found),
            full_support_given_bridge_found=int(sum(r["full_support"] for r in found)),
            median_hop2_rank_step2_query=float(np.median([r["hop2_rank_step2_query"] for r in found])),
            median_hop2_rank_bridge_only_query=float(np.median([r["hop2_rank_bridge_only_query"] for r in found])),
            hop2_rank_le4_step2_query=sum(r["hop2_rank_step2_query"] <= 4 for r in found),
            hop2_rank_le4_bridge_only_query=sum(r["hop2_rank_bridge_only_query"] <= 4 for r in found))
    rid = new_run_id(dt.date.today().strftime("%Y%m%d"), "analysis_mh2_bridge_ranks")
    out = RESULTS / rid
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(agentic_iter=cfg, k=10, type="multi_hop_2"), indent=1))
    (out / "metrics.json").write_text(json.dumps(summary, indent=1))
    with open(out / "per_question.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    log_run(rid, "uv run experiments/analysis_bridge_ranks.py",
            "SUPPLEMENTARY mechanism analysis, frozen agentic_iter on MH2 dev+test (uses gold bridges for analysis)",
            "; ".join(f"{s}: bridge found at step 1 {v['bridge_found_step1']}/{v['n']}, full support given found "
                      f"{v['full_support_given_bridge_found']}/{v['bridge_found_step1']}, median hop-2 rank "
                      f"{v['median_hop2_rank_step2_query']:.0f} (step-2 query) vs {v['median_hop2_rank_bridge_only_query']:.0f}"
                      f" (bridge-only query)" for s, v in summary.items()))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
