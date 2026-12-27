# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2"]
# ///
"""Paired bootstrap of typed_walk vs hybrid+CE, a post-hoc classifier combination, and seed_ref anchor groups.

From saved per-question outputs only (no retrieval). Usage: uv run experiments/analysis_typed_walk_vs_ce.py
"""
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, ROOT, load_jsonl  # noqa: E402
from src.metrics import bootstrap_indices, ci  # noqa: E402
from src.router import classify  # noqa: E402

SEEDS = [13, 14, 15]
MH = ["multi_hop_2", "multi_hop_3"]
CMD = "uv run experiments/analysis_typed_walk_vs_ce.py"


def runs(seed):
    if seed == 13:
        return dict(walk="20261111_posthoc_test_typed_walk", ce="20261111_posthoc_test_round2_systems",
                    questions=ROOT / "data" / "eval" / "splits" / "test.jsonl")
    p = f"20261111_rep_seed{seed}"
    return dict(walk=f"{p}_test_typed_walk", ce=f"{p}_test_round2_systems",
                questions=ROOT / "data" / "replicates" / f"seed{seed}" / "eval" / "splits" / "test.jsonl")


def paired(a_rows, b_rows):
    assert [r["id"] for r in a_rows] == [r["id"] for r in b_rows]
    types = [r["type"] for r in a_rows]
    bidx = bootstrap_indices(types, 1000, 13)
    d = np.array([x["full_support"] - y["full_support"] for x, y in zip(a_rows, b_rows)])
    return {t: dict(mean=float(d[[i for i, ty in enumerate(types) if t == "overall" or ty == t]].mean()),
                    ci95=ci(d, bidx[t])) for t in ANSWERABLE + ["overall"]}


def anchor_group(q, directory_ids):
    """How typed_walk would resolve the anchor (mirrors TypedWalk.anchor, without running retrieval)."""
    refs = q.get("seed_refs") or []
    for ref in refs:
        if re.fullmatch(r"INC-\d+", ref):
            return "incident"
        # non-directory seed_ref (skill phrase or decision text)
        if ref.lower() not in directory_ids:
            return "non_incident_seed_ref"
    return "directory"


def main():
    day = dt.date.today().strftime("%Y%m%d")
    out_metrics = dict(
        label="POST-HOC on seed 13; seeds 14/15 designed after seed-13 results, untuned. "
              "Combination uses the frozen surface-cue classifier (no gold type). From saved outputs only.",
        paired_typed_walk_minus_ce={}, combo={}, anchors={})
    for seed in SEEDS:
        r = runs(seed)
        qs = {q["id"]: q for q in load_jsonl(r["questions"])}
        data_root = ROOT / "data" if seed == 13 else ROOT / "data" / "replicates" / f"seed{seed}"
        directory = load_jsonl(data_root / "directory" / "entities.jsonl")
        dir_aliases = set()
        for e in directory:
            dir_aliases.add(e["name"].lower())
            dir_aliases.update(a.lower() for a in e["aliases"])
            dir_aliases.add(e["id"].lower())

        walk = [x for x in load_jsonl(RESULTS / r["walk"] / "per_question" / "typed_walk_k10.jsonl")
                if x["type"] in ANSWERABLE]
        ce = [x for x in load_jsonl(RESULTS / r["ce"] / "per_question" / "ce_rerank_k10.jsonl")
              if x["type"] in ANSWERABLE]
        assert [x["id"] for x in walk] == [x["id"] for x in ce]
        out_metrics["paired_typed_walk_minus_ce"][seed] = paired(walk, ce)

        # post-hoc combination: typed_walk when the frozen classifier says multi_hop, else hybrid+CE
        combo_fs, combo_exam, routes = [], [], defaultdict(int)
        for w, c in zip(walk, ce):
            route = classify(qs[w["id"]]["question"])
            routes[route] += 1
            use_walk = route == "multi_hop"
            combo_fs.append(w["full_support"] if use_walk else c["full_support"])
            combo_exam.append(w["examined"] if use_walk else c["examined"])
        types = [x["type"] for x in walk]
        bidx = bootstrap_indices(types, 1000, 13)
        out_metrics["combo"][seed] = dict(
            label="POST-HOC: typed_walk if frozen classifier predicts multi_hop, else hybrid+CE",
            overall=float(np.mean(combo_fs)), overall_ci95=ci(combo_fs, bidx["overall"]),
            by_type={t: float(np.mean([combo_fs[i] for i, ty in enumerate(types) if ty == t])) for t in ANSWERABLE},
            examined=float(np.mean(combo_exam)), classifier_counts=dict(routes),
            paired_minus_ce=paired(
                [dict(id=w["id"], type=w["type"], full_support=fs) for w, fs in zip(walk, combo_fs)], ce),
            paired_minus_typed_walk=paired(
                [dict(id=w["id"], type=w["type"], full_support=fs) for w, fs in zip(walk, combo_fs)], walk))

        # anchor groups on multi-hop only
        groups = defaultdict(lambda: {t: [0, 0] for t in MH})  # [supported, n]
        for w in walk:
            if w["type"] not in MH:
                continue
            g = anchor_group(qs[w["id"]], dir_aliases)
            groups[g][w["type"]][0] += int(w["full_support"])
            groups[g][w["type"]][1] += 1
        out_metrics["anchors"][seed] = {
            g: {t: dict(full_support=(v[t][0] / v[t][1] if v[t][1] else None), n=v[t][1], supported=v[t][0])
                for t in MH} | {"n_multi_hop": sum(v[t][1] for t in MH)} for g, v in groups.items()}

    rid = new_run_id(day, "analysis_typed_walk_vs_ce")
    out = RESULTS / rid
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(
        seeds=SEEDS, k=10, n_boot=1000, bootstrap_seed=13,
        sources={s: {k: v if isinstance(v, str) else str(v) for k, v in runs(s).items()} for s in SEEDS},
        combo="typed_walk if classify(question)==multi_hop else ce_rerank; POST-HOC"), indent=1))
    (out / "metrics.json").write_text(json.dumps(out_metrics, indent=1))

    # headline for the log
    parts = []
    for s in SEEDS:
        d = out_metrics["paired_typed_walk_minus_ce"][s]["overall"]
        c = out_metrics["combo"][s]
        parts.append(f"seed{s}: walk-CE overall {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]; "
                     f"combo overall {c['overall']:.3f}")
    log_run(rid, CMD, "POST-HOC analysis from saved per-question outputs: paired typed_walk−CE @k=10; "
            "POST-HOC combo (classifier→typed_walk on multi_hop else CE); multi-hop anchor-group support",
            "; ".join(parts))
    print(json.dumps(out_metrics, indent=1))
    print(rid)


if __name__ == "__main__":
    main()
