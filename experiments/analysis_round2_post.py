# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2", "matplotlib==3.11.2"]
# ///
"""POST-HOC post-processing of round-2 outputs (no retrieval).

1. Rule-8 check: per-template breakdown for every round-2 system slice whose dev and test full_support@10
   differ by more than 0.2, with frozen hybrid and dense on the same templates as controls.
2. Paired bootstrap differences (test, k=10 and k=20) of each round-2 system against frozen hybrid and BM25.

Usage: uv run experiments/analysis_round2_post.py
"""
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, load_jsonl, load_split  # noqa: E402
from src.metrics import bootstrap_indices, ci  # noqa: E402
from src.report import latest  # noqa: E402

FROZEN = {"dev": "20261111_dev_main_r2", "test": "20261111_test_main"}
NEW = ["ce_rerank", "dense_bge", "ppr", "graph_local_bm25", "agentic_iter_bm25"]


def main():
    r2 = {"dev": latest("dev_round2_systems").name, "test": latest("posthoc_test_round2_systems").name}
    rows = lambda split, s, k: load_jsonl(RESULTS / (r2[split] if s in NEW else FROZEN[split])  # noqa: E731
                                          / "per_question" / f"{s}_k{k}.jsonl")
    template = {q["id"]: q["template"] for s in ("dev", "test") for q in load_split(s)}
    flags = json.loads((RESULTS / r2["test"] / "dev_test_gap_check.json").read_text())
    gaps = []
    for f in flags:
        cells = defaultdict(dict)
        for split in ("dev", "test"):
            for s in (f["system"], "hybrid", "dense"):
                acc = defaultdict(list)
                for r in rows(split, s, 10):
                    if r["type"] == f["type"]:
                        acc[template[r["id"]]].append(r["full_support"])
                for t, v in acc.items():
                    cells[t][f"{split}/{s}"] = [int(sum(v)), len(v)]
        dev_t = {t for t, c in cells.items() if any(k.startswith("dev/") for k in c)}
        shared = {}
        for split in ("dev", "test"):
            for s in (f["system"], "hybrid"):
                hit = sum(c.get(f"{split}/{s}", [0, 0])[0] for t, c in cells.items() if t in dev_t)
                n = sum(c.get(f"{split}/{s}", [0, 0])[1] for t, c in cells.items() if t in dev_t)
                shared[f"{split}/{s}"] = [hit, n]
        gaps.append(dict(flag=f, by_template=dict(sorted(cells.items())), on_dev_templates_only=shared,
                         test_only_templates=sorted(set(cells) - dev_t)))
    paired = {}
    for k in (10, 20):
        base = {s: [r for r in rows("test", s, k) if r["type"] in ANSWERABLE] for s in ["hybrid", "bm25"] + NEW}
        types = [r["type"] for r in base["hybrid"]]
        bidx = bootstrap_indices(types)
        for s in NEW:
            for b in ("hybrid", "bm25"):
                assert [r["id"] for r in base[s]] == [r["id"] for r in base[b]]
                d = np.array([x["full_support"] - y["full_support"] for x, y in zip(base[s], base[b])])
                paired[f"k{k}/{s}-{b}"] = {
                    t: dict(mean=float(d[[i for i, ty in enumerate(types) if t == "overall" or ty == t]].mean()),
                            ci95=ci(d, bidx[t])) for t in ANSWERABLE + ["overall"]}
    rid = new_run_id(dt.date.today().strftime("%Y%m%d"), "posthoc_round2_postprocessing")
    out = RESULTS / rid
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(sources=dict(round2=r2, frozen=FROZEN)), indent=1))
    (out / "metrics.json").write_text(json.dumps(dict(label="POST-HOC", dev_test_gaps=gaps, paired_vs_frozen=paired),
                                                 indent=1))
    p = paired
    log_run(rid, "uv run experiments/analysis_round2_post.py",
            "POST-HOC: rule-8 per-template gap check and paired bootstrap of round-2 systems vs frozen hybrid/BM25 (test)",
            "; ".join(f"{s}-hybrid overall k10 {p[f'k10/{s}-hybrid']['overall']['mean']:+.3f} "
                      f"[{p[f'k10/{s}-hybrid']['overall']['ci95'][0]:+.3f},{p[f'k10/{s}-hybrid']['overall']['ci95'][1]:+.3f}]"
                      for s in NEW)
            + "; gaps: " + "; ".join(f"{g['flag']['system']}/{g['flag']['type']} on dev templates only: "
                                    f"{g['on_dev_templates_only']}" for g in gaps))
    print(json.dumps(dict(gaps=[dict(flag=g["flag"], shared=g["on_dev_templates_only"], test_only=g["test_only_templates"])
                                for g in gaps],
                          paired={k: {t: (round(v[t]["mean"], 3), [round(x, 3) for x in v[t]["ci95"]])
                                      for t in ("multi_hop_2", "aggregation", "overall")} for k, v in p.items()}),
                     indent=1))


if __name__ == "__main__":
    main()
