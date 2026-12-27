# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2", "matplotlib==3.11.2"]
# ///
"""Cross-seed aggregate (seeds 13, 14, 15) and the pre-registered claim checks in PLAN.md.

Reads saved per-question outputs and metrics only (no retrieval). Writes
experiments/results/<day>_rep_cross_seed_aggregate/ and paper/tables/replicates.tex.
Usage: uv run experiments/aggregate_seeds.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, ROOT, load_jsonl  # noqa: E402
from src.metrics import bootstrap_indices, ci  # noqa: E402

SEEDS = [13, 14, 15]
ROUND1 = ["bm25", "dense", "hybrid", "graph_local", "agentic_iter", "router", "router_oracle"]
ROUND2 = ["ce_rerank", "dense_bge", "ppr", "graph_local_bm25", "agentic_iter_bm25"]
ORACLE_SYSTEMS = {"router_oracle"}
REAL = [s for s in ROUND1 + ROUND2 if s not in ORACLE_SYSTEMS]
FLAT_R1 = ["bm25", "dense", "hybrid"]
FLAT_ALL = FLAT_R1 + ["dense_bge", "ce_rerank"]
STRUCT_R1 = ["graph_local", "agentic_iter"]
# designed after the seed-13 results; shown in the table, excluded from the pre-registered claim checks
WALK = ["typed_walk"]
TYPES = ANSWERABLE + ["overall"]
CMD = "uv run experiments/aggregate_seeds.py"


def runs(seed):
    if seed == 13:
        return dict(main="20261111_test_main", round2="20261111_posthoc_test_round2_systems",
                    nocap="20261111_posthoc_test_graph_local_nocap", typed="20261111_posthoc_typed_graph_oracle",
                    bridge="20261111_posthoc_test_oracle_bridge_merges", walk="20261111_posthoc_test_typed_walk")
    p = f"20261111_rep_seed{seed}"
    return dict(main=f"{p}_test_main", round2=f"{p}_test_round2_systems", nocap=f"{p}_test_graph_local_nocap",
                typed=f"{p}_typed_graph_oracle", bridge=f"{p}_test_oracle_bridge_merges", walk=f"{p}_test_typed_walk")


def load_rows(seed, system, k):
    r = runs(seed)
    if system in ROUND1:
        run = r["main"]
    elif system in ROUND2:
        run = r["round2"]
    elif system in WALK:
        run = r["walk"]
    else:
        run = r["nocap"]
    return [x for x in load_jsonl(RESULTS / run / "per_question" / f"{system}_k{k}.jsonl") if x["type"] in ANSWERABLE]


def fs_by_type(rows):
    out = {t: float(np.mean([r["full_support"] for r in rows if t == "overall" or r["type"] == t])) for t in TYPES}
    out["examined"] = float(np.mean([r["examined"] for r in rows]))
    return out


def paired(a_rows, b_rows):
    assert [r["id"] for r in a_rows] == [r["id"] for r in b_rows]
    types = [r["type"] for r in a_rows]
    bidx = bootstrap_indices(types)
    d = np.array([x["full_support"] - y["full_support"] for x, y in zip(a_rows, b_rows)])
    return {t: dict(mean=float(d[[i for i, ty in enumerate(types) if t == "overall" or ty == t]].mean()),
                    ci95=ci(d, bidx[t])) for t in TYPES}


def checks(seed, fs, rows10):
    c = {}
    # H1: a structured round-1 system beats the best flat round-1 system on a multi-hop slice, paired CI > 0
    h1 = {}
    for t in ("multi_hop_2", "multi_hop_3"):
        best_flat = max(FLAT_R1, key=lambda s: fs[s]["k10"][t])
        cmp = {s: paired(rows10[s], rows10[best_flat])[t] for s in STRUCT_R1}
        h1[t] = dict(best_flat=best_flat, diffs=cmp, supported=any(v["mean"] > 0 and v["ci95"][0] > 0 for v in cmp.values()))
    n_sup = sum(v["supported"] for v in h1.values())
    c["H1"] = dict(detail=h1, verdict="supported" if n_sup == 2 else "partial" if n_sup == 1 else "refuted")
    # H2: best flat within 0.05 of best structured on single_hop (refuted only by a >0.05 gain with CI > 0)
    bf = max(FLAT_R1, key=lambda s: fs[s]["k10"]["single_hop"])
    bs = max(STRUCT_R1, key=lambda s: fs[s]["k10"]["single_hop"])
    d = paired(rows10[bs], rows10[bf])["single_hop"]
    gap = fs[bs]["k10"]["single_hop"] - fs[bf]["k10"]["single_hop"]
    c["H2"] = dict(best_flat=bf, best_structured=bs, structured_minus_flat=gap, ci95=d["ci95"],
                   verdict="supported" if gap <= 0.05 else "refuted" if d["ci95"][0] > 0 else "inconclusive")
    # H3: router >= 90% of router_oracle overall and fewer docs than always-agentic
    r, o, a = fs["router"]["k10"], fs["router_oracle"]["k10"], fs["agentic_iter"]["k10"]
    c["H3"] = dict(router=r["overall"], router_oracle=o["overall"], ratio=r["overall"] / o["overall"],
                   router_docs=r["examined"], agentic_docs=a["examined"],
                   verdict="supported" if r["overall"] >= 0.9 * o["overall"] and r["examined"] < a["examined"] else "refuted")
    # flat competitive on single-hop (all real systems)
    bf = max(FLAT_ALL, key=lambda s: fs[s]["k10"]["single_hop"])
    br = max(REAL, key=lambda s: fs[s]["k10"]["single_hop"])
    c["flat_competitive_single_hop"] = dict(best_flat=bf, best_real=br,
                                            gap=fs[br]["k10"]["single_hop"] - fs[bf]["k10"]["single_hop"],
                                            holds=fs[br]["k10"]["single_hop"] - fs[bf]["k10"]["single_hop"] <= 0.05)
    # cross-encoder best overall, via aggregation
    best_other = max((s for s in REAL if s != "ce_rerank"), key=lambda s: fs[s]["k10"]["overall"])
    d = paired(rows10["ce_rerank"], rows10["hybrid"])
    largest = max(ANSWERABLE, key=lambda t: d[t]["mean"])
    c["ce_best_overall_via_aggregation"] = dict(
        ce_overall=fs["ce_rerank"]["k10"]["overall"], best_other=best_other,
        best_other_overall=fs[best_other]["k10"]["overall"], ce_minus_hybrid=d, largest_gain_slice=largest,
        holds=bool(fs["ce_rerank"]["k10"]["overall"] >= fs[best_other]["k10"]["overall"] and largest == "aggregation"
                   and d["aggregation"]["ci95"][0] > 0))
    # no real system solves three-hop
    mx = {k: max(REAL, key=lambda s: fs[s][k]["multi_hop_3"]) for k in ("k10", "k20")}
    c["no_real_system_solves_three_hop"] = dict(
        max_k10=[mx["k10"], fs[mx["k10"]]["k10"]["multi_hop_3"]], max_k20=[mx["k20"], fs[mx["k20"]]["k20"]["multi_hop_3"]],
        holds=fs[mx["k10"]]["k10"]["multi_hop_3"] <= 0.10)
    # typed-graph curve declines with precision (hybrid base, parsed path, dev+test pooled)
    tm = json.loads((RESULTS / runs(seed)["typed"] / "metrics.json").read_text())["curves"]
    cur, ok = {}, True
    for t in ("multi_hop_2", "multi_hop_3"):
        for k in (10, 20):
            v = [tm[f"hybrid/parsed/{p}/k{k}"][f"{t}/devtest"]["full_support"] for p in ("p1.0", "p0.7", "p0.5")]
            cur[f"{t}/k{k}"] = v
            ok &= v[0] > v[1] > v[2] and v[0] - v[2] >= 0.10
    c["typed_graph_declines_with_precision"] = dict(curves_p10_p07_p05=cur, holds=bool(ok))
    # co-mention precision affects cost, not support (uncapped graph_local, w8 vs w1)
    nm = json.loads((RESULTS / runs(seed)["nocap"] / "metrics.json").read_text())
    w1, w8 = nm["graph_local_allnb_w1"], nm["graph_local_allnb_w8"]
    d = paired(load_rows(seed, "graph_local_allnb_w8", 10), load_rows(seed, "graph_local_allnb_w1", 10))["overall"]
    p1, p8 = w1["edges_used"]["precision_micro"], w8["edges_used"]["precision_micro"]
    e1, e8 = w1["k10"]["overall"]["examined"], w8["k10"]["overall"]["examined"]
    c["comention_precision_cost_not_support"] = dict(
        edge_precision_w1=p1, edge_precision_w8=p8, docs_w1=e1, docs_w8=e8, fs_w8_minus_w1=d,
        holds=bool(p8 > p1 and e8 <= 0.5 * e1 and ((d["ci95"][0] <= 0 <= d["ci95"][1]) or
                                                    (d["ci95"][0] >= -0.05 and d["ci95"][1] <= 0.05))))
    return c


def fmt(vals):
    return f"{np.mean(vals):.2f} ({min(vals):.2f}--{max(vals):.2f})"


def table(agg, typed_row, walk):
    rows = [("BM25", "bm25"), ("Hybrid", "hybrid"), ("Hybrid+CE", "ce_rerank"), ("Graph-local", "graph_local"),
            ("Agentic-iter (BM25)", "agentic_iter_bm25"), ("Router", "router"), ("PPR", "ppr")]
    lines = [
        "% Generated by experiments/aggregate_seeds.py from experiments/results/*_rep_cross_seed_aggregate/metrics.json. Do not edit.",
        "% Single-column table.",
        r"\begin{table}[t]", r"\centering",
        r"\caption{Full support at $k=10$ on the test split of three independently generated corpora "
        r"(seeds 13, 14, 15): mean (min--max) over seeds. Configurations were frozen on seed 13; seeds 14 and 15 "
        r"are held-out replications with no re-tuning. Seed-13 values for Hybrid+CE, Agentic-iter (BM25), PPR, and "
        r"the oracle row were obtained post hoc. $n$ per seed: 147 answerable test questions, 42 two-hop. "
        r"$^\ddagger$Designed after the seed-13 results and the replicate baseline and oracle runs, "
        r"with no tuning: post hoc on seed 13, untuned on seeds 14 and 15. "
        r"$^\dagger$Oracle diagnostic (gold typed graph, precision 1.0); an upper bound, not a system.}",
        r"\label{tab:replicates}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|c|c|}", r"\hline", r"System & Overall & Two-hop \\", r"\hline"]
    for label, s in rows:
        lines.append(f"{label} & {fmt(agg[s]['overall'])} & {fmt(agg[s]['multi_hop_2'])} \\\\")
    lines += [r"\hline", f"Typed walk$^\\ddagger$ & {fmt(walk['overall'])} & {fmt(walk['multi_hop_2'])} \\\\",
              f"Typed-graph oracle$^\\dagger$ & -- & {fmt(typed_row)} \\\\", r"\hline",
              r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    day = dt.date.today().strftime("%Y%m%d")
    per_seed, chk, typed_row, bridge, per_seed_walk = {}, {}, [], {}, {}
    for seed in SEEDS:
        fs, rows10 = {}, {}
        for s in REAL + sorted(ORACLE_SYSTEMS):
            fs[s] = {f"k{k}": fs_by_type(load_rows(seed, s, k)) for k in (5, 10, 20)}
            rows10[s] = load_rows(seed, s, 10)
        per_seed[seed] = fs
        per_seed_walk[seed] = fs_by_type(load_rows(seed, "typed_walk", 10))
        chk[seed] = checks(seed, fs, rows10)
        tm = json.loads((RESULTS / runs(seed)["typed"] / "metrics.json").read_text())
        typed_row.append(tm["curves"]["hybrid/parsed/p1.0/k10"]["multi_hop_2/test"]["full_support"])
        bm = json.loads((RESULTS / runs(seed)["bridge"] / "metrics.json").read_text())
        bridge[seed] = dict(
            parse_accuracy_test=[tm["parse_accuracy"]["test"]["path_exact"], tm["parse_accuracy"]["test"]["n"]],
            typed_test={f"{t}/k{k}": tm["curves"][f"hybrid/parsed/p1.0/k{k}"][f"{t}/test"]["full_support"]
                        for t in ("multi_hop_2", "multi_hop_3") for k in (10, 20)},
            oracle_bridge_step1_first={f"{t}/k{k}": bm["oracle_bridge_step1_first"][f"k{k}"][t]["full_support"]
                                       for t in ("multi_hop_2", "multi_hop_3") for k in (10, 20)})
    agg = {s: {t: [per_seed[seed][s]["k10"][t] for seed in SEEDS] for t in TYPES + ["examined"]}
           for s in REAL + sorted(ORACLE_SYSTEMS)}
    summary = {s: {t: dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)), per_seed=v)
                   for t, v in d.items()} for s, d in agg.items()}
    claims = {}
    for name in chk[13]:
        if name.startswith("H"):
            ref = chk[13][name]["verdict"]
            claims[name] = dict(seed13=ref, **{f"seed{s}": chk[s][name]["verdict"] for s in (14, 15)},
                                holds_on_replicates=all(chk[s][name]["verdict"] == ref for s in (14, 15)))
        else:
            claims[name] = dict(**{f"seed{s}": chk[s][name]["holds"] for s in SEEDS},
                                holds_on_replicates=all(chk[s][name]["holds"] for s in (14, 15)))
    rid = new_run_id(day, "rep_cross_seed_aggregate")
    out = RESULTS / rid
    out.mkdir(parents=True)
    sources = {s: runs(s) for s in SEEDS}
    (out / "config.json").write_text(json.dumps(dict(seeds=SEEDS, sources=sources, k_main=10,
                                                     checks="experiments/PLAN.md, held-out replication section"), indent=1))
    (out / "metrics.json").write_text(json.dumps(dict(
        label="seeds 14/15: HELD-OUT REPLICATION (no re-tuning); seed 13: frozen test runs + post-hoc round-2 runs; "
              "typed-graph and oracle-bridge entries are ORACLE DIAGNOSTICS (upper bounds)",
        full_support_k10=summary, per_seed_all_k=per_seed, claims=claims, checks=chk,
        typed_graph_oracle_p1_mh2_test_k10=typed_row, oracle_diagnostics=bridge,
        typed_walk_k10=dict(label="designed after seed-13 results; POST-HOC on seed 13, untuned on 14/15; "
                                  "not part of the pre-registered claim checks", per_seed=per_seed_walk)), indent=1))
    walk = {t: [per_seed_walk[seed][t] for seed in SEEDS] for t in TYPES}
    tex = table(agg, typed_row, walk)
    (ROOT / "paper" / "tables" / "replicates.tex").write_text(tex)
    log_run(rid, CMD, "cross-seed aggregate of saved test outputs (seeds 13-15, k=10) and pre-registered claim checks; "
            "typed-graph row is an ORACLE DIAGNOSTIC",
            "; ".join(f"{s} overall {fmt(agg[s]['overall'])} MH2 {fmt(agg[s]['multi_hop_2'])}"
                      for s in ("bm25", "hybrid", "ce_rerank", "graph_local", "agentic_iter_bm25", "router", "ppr"))
            + f"; typed oracle p=1.0 MH2 {fmt(typed_row)}; claims: "
            + ", ".join(f"{n}={'held' if v['holds_on_replicates'] else 'FAILED'}" for n, v in claims.items()))
    print(f"{'system':20s} " + " ".join(f"{t:>20s}" for t in TYPES))
    for s in REAL + sorted(ORACLE_SYSTEMS):
        print(f"{s:20s} " + " ".join(f"{fmt(agg[s][t]):>20s}" for t in TYPES))
    print(f"{'typed_oracle p=1.0':20s} MH2 test {fmt(typed_row)}")
    print(json.dumps(claims, indent=1))
    print(json.dumps(bridge, indent=1))
    print(rid)


if __name__ == "__main__":
    main()
