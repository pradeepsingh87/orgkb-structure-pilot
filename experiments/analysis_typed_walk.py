# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2"]
# ///
"""Round-3 analysis of typed_walk across seeds 13-15 (test), from saved outputs only.

- cross-seed mean (min-max) of full support, bridge accuracy, and paired differences
- fraction of the typed-graph oracle's (p=1.0) gain over hybrid that typed_walk recovers
- consistency check: on questions where typed_walk's bridges are exactly right, its full support equals the
  oracle's at p=1.0 (same queries, same merge)
- rule-8 dev/test gap check
- writer confirmations on seed 13 test: oracle-bridge two-/three-hop values and the frozen agentic_iter
  "bridge found at step 1 / supported given found" counts
Usage: uv run experiments/analysis_typed_walk.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, load_jsonl  # noqa: E402

SEEDS = [13, 14, 15]
SYSTEMS = ["typed_walk", "typed_walk_top2"]
MH = ["multi_hop_2", "multi_hop_3"]


def runs(seed):
    if seed == 13:
        return dict(walk={"dev": "20261111_dev_typed_walk", "test": "20261111_posthoc_test_typed_walk"},
                    main="20261111_test_main", typed="20261111_posthoc_typed_graph_oracle")
    p = f"20261111_rep_seed{seed}"
    return dict(walk={"dev": f"{p}_dev_typed_walk", "test": f"{p}_test_typed_walk"}, main=f"{p}_test_main",
                typed=f"{p}_typed_graph_oracle")


def mmm(v):
    return dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)), per_seed=[float(x) for x in v])


def main():
    per_seed, consistency, gaps = {}, {}, []
    for seed in SEEDS:
        r = runs(seed)
        wm = {s: json.loads((RESULTS / r["walk"][s] / "metrics.json").read_text())["systems"] for s in ("dev", "test")}
        main_m = json.loads((RESULTS / r["main"] / "metrics.json").read_text())["systems"]
        typed_pq = load_jsonl(RESULTS / r["typed"] / "per_question" / "per_question.jsonl")
        per_seed[seed] = {}
        for name in SYSTEMS:
            for k in (10, 20):
                m = wm["test"][name][f"k{k}"]
                rec = {}
                for t in MH:
                    hyb = main_m["hybrid"][f"k{k}"][t]["full_support"]
                    orc = m["oracle_at_matching_bridge_accuracy"][t]["oracle_p1_full_support"]
                    rec[t] = (m[t]["full_support"] - hyb) / (orc - hyb) if orc > hyb else None
                per_seed[seed][f"{name}/k{k}"] = dict(
                    overall=m["overall"]["full_support"], overall_ci95=m["overall"]["full_support_ci95"],
                    **{t: m[t]["full_support"] for t in ANSWERABLE},
                    examined=m["overall"]["examined"], calls=m["overall"]["calls"],
                    bridges=m["bridges"], paired=m["paired"], oracle_match=m["oracle_at_matching_bridge_accuracy"],
                    hybrid={t: main_m["hybrid"][f"k{k}"][t]["full_support"] for t in ANSWERABLE + ["overall"]},
                    bm25={t: main_m["bm25"][f"k{k}"][t]["full_support"] for t in ANSWERABLE + ["overall"]},
                    fraction_of_oracle_gain_recovered=rec)
                for t in ANSWERABLE:
                    g = wm["dev"][name][f"k{k}"][t]["full_support"] - m[t]["full_support"]
                    if abs(g) > 0.2:
                        gaps.append(dict(seed=seed, system=name, k=k, type=t, dev_minus_test=g))
            # consistency: bridge-exact questions, typed_walk (top-1) vs oracle p=1.0 parsed path, test
        for k in (10, 20):
            rows = load_jsonl(RESULTS / r["walk"]["test"] / "per_question" / f"typed_walk_k{k}.jsonl")
            orc = {x["id"]: x["full_support"] for x in typed_pq
                   if x["key"] == f"hybrid/parsed/p1.0/k{k}" and x["origin"] == "test"}
            ok = [x for x in rows if x["type"] in MH and x["bridge_exact"] and x["path_exact"]]
            same = sum(abs(x["full_support"] - orc[x["id"]]) < 1e-9 for x in ok)
            consistency[f"seed{seed}/k{k}"] = f"{same}/{len(ok)}"
    cross = {}
    for key in per_seed[13]:
        d = {s: per_seed[s][key] for s in SEEDS}
        cross[key] = dict(
            overall=mmm([d[s]["overall"] for s in SEEDS]),
            **{t: mmm([d[s][t] for s in SEEDS]) for t in ANSWERABLE},
            bridge_exact={t: mmm([d[s]["bridges"][t]["bridge_exact"] for s in SEEDS]) for t in MH},
            oracle_interpolated={t: mmm([d[s]["oracle_match"][t]["oracle_full_support_interpolated"] for s in SEEDS])
                                 for t in MH},
            oracle_p1={t: mmm([d[s]["oracle_match"][t]["oracle_p1_full_support"] for s in SEEDS]) for t in MH},
            fraction_of_oracle_gain_recovered={
                t: mmm([d[s]["fraction_of_oracle_gain_recovered"][t] for s in SEEDS
                        if d[s]["fraction_of_oracle_gain_recovered"][t] is not None]) for t in MH})
    # writer confirmations (seed 13 test)
    ob = json.loads((RESULTS / "20261111_posthoc_test_oracle_bridge_merges" / "metrics.json").read_text())
    br = json.loads((RESULTS / "20261111_analysis_mh2_bridge_ranks" / "metrics.json").read_text())["test"]
    writer = dict(
        oracle_bridge_seed13_test={m: {f"{t}/k{k}": ob[m][f"k{k}"][t]["full_support"] for t in MH for k in (10, 20)}
                                   for m in ob if m.startswith("oracle_bridge_")},
        agentic_iter_frozen_seed13_test_two_hop=dict(
            source="20261111_analysis_mh2_bridge_ranks (multi_hop_2 only)", n=br["n"],
            bridge_found_step1=br["bridge_found_step1"],
            full_support_given_bridge_found=br["full_support_given_bridge_found"]))
    day = dt.date.today().strftime("%Y%m%d")
    rid = new_run_id(day, "analysis_typed_walk")
    out = RESULTS / rid
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(seeds=SEEDS, sources={s: runs(s) for s in SEEDS}), indent=1))
    res = dict(label="typed_walk: seed 13 test POST-HOC; seeds 14/15 designed after seed-13 results, untuned. "
                     "Oracle columns are ORACLE DIAGNOSTICS (upper bounds).",
               cross_seed=cross, per_seed=per_seed, consistency_bridge_exact_vs_oracle_p1=consistency,
               dev_test_gaps_over_0_2=gaps, writer_confirmations=writer)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    c = cross
    log_run(rid, "uv run experiments/analysis_typed_walk.py",
            "cross-seed typed_walk analysis (test, seeds 13-15); POST-HOC on seed 13; oracle comparison is an ORACLE "
            "DIAGNOSTIC",
            "; ".join(f"{key}: all {v['overall']['mean']:.3f} ({v['overall']['min']:.3f}-{v['overall']['max']:.3f}) "
                      f"MH2 {v['multi_hop_2']['mean']:.3f} MH3 {v['multi_hop_3']['mean']:.3f} "
                      f"bridge MH2 {v['bridge_exact']['multi_hop_2']['mean']:.3f}" for key, v in c.items())
            + f"; consistency {consistency}; gaps>0.2: {len(gaps)}")
    print(json.dumps(dict(cross_seed=cross, consistency=consistency, gaps=gaps, writer=writer), indent=1))
    print(rid)


if __name__ == "__main__":
    main()
