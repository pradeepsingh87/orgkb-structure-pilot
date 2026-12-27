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
"""Round-2 analyses (see experiments/PLAN_round2.md). All seed-13 test-split results are POST-HOC.

Usage: uv run experiments/run_round2.py                 (all runs, then tables and figure)
       uv run experiments/run_round2.py --report-only   (regenerate round-2 tables and figure from results)
       uv run experiments/analysis_round2_post.py       (afterwards: rule-8 gap check, paired CIs)
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import CachedScorer, RESULTS, log_run, new_run_id, run_system  # noqa: E402
from src.agentic import AgenticIter  # noqa: E402
from src.common import ANSWERABLE, EXP, Corpus, load_jsonl, load_split  # noqa: E402
from src.diagnostics import OracleBridge  # noqa: E402
from src.flat import (BGE_MODEL, BGE_REVISION, BM25, CE_MODEL, CE_REVISION, Dense, DenseBGE,  # noqa: E402
                      CrossEncoderRerank, FlatSystem, Hybrid)
from src.graph_local import GraphLocal  # noqa: E402
from src.metrics import bootstrap_indices, ci, summarize  # noqa: E402
from src.ppr import PPR  # noqa: E402
from src.typed_oracle import TypedGraph, TypedGraphRetriever, gold_anchor, load_world, parse_path  # noqa: E402

FROZEN_MAIN = {"dev": "20261111_dev_main_r2", "test": "20261111_test_main"}
ROUND1 = ["bm25", "dense", "hybrid", "graph_local", "agentic_iter"]
NEW = ["ce_rerank", "dense_bge", "ppr", "graph_local_bm25", "agentic_iter_bm25"]
MH = ["multi_hop_2", "multi_hop_3"]
CMD = "uv run experiments/run_round2.py"


def rng_ci(values, n=1000, seed=13):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    stats = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def write_run(rid, config, metrics, per_question=None):
    out = RESULTS / rid
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if per_question:
        (out / "per_question").mkdir(exist_ok=True)
        for name, rows in per_question.items():
            with open(out / "per_question" / f"{name}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)


def eval_systems(systems, split, ks, corpus):
    """Per-system, per-k metrics with stratified bootstrap CIs on every type slice."""
    qs = load_split(split)
    ans_types = [q["type"] for q in qs if q["type"] in ANSWERABLE]
    bidx = bootstrap_indices(ans_types)
    metrics, pq = {}, {}
    for name, sysobj in systems.items():
        metrics[name] = {}
        for k in ks:
            rows = run_system(sysobj, qs, k, corpus)
            pq[f"{name}_k{k}"] = rows
            m = summarize(rows)
            v = [r["full_support"] for r in rows if r["type"] in ANSWERABLE]
            for t in ANSWERABLE + ["overall"]:
                m[t]["full_support_ci95"] = ci(v, bidx[t])
            metrics[name][f"k{k}"] = m
    return metrics, pq


# ------------------------------------------------------------------ item 1: typed-graph oracle

CONDITIONS = [("p1.0", 1.0, 0.0), ("p0.9", 0.9, 0.0), ("p0.7", 0.7, 0.0), ("p0.5", 0.5, 0.0), ("drop0.3", 1.0, 0.3)]


def rid_for(split, name, prefix):
    """Seed 13: posthoc_ prefix on test runs. Replicates: <prefix>_<split>_<name>."""
    if prefix:
        return f"{prefix}_{split}_{name}"
    return ("posthoc_" if split == "test" else "") + f"{split}_{name}"


def split_tag(split, tag):
    return tag if tag is not None else ("POST-HOC " if split == "test" else "")


def typed_graph_oracle(corpus, scorers, day, conditions=CONDITIONS, run_name="posthoc_typed_graph_oracle",
                       main_runs=FROZEN_MAIN, tag="POST-HOC"):
    world = load_world()
    graph = TypedGraph(world, corpus.directory)
    qs = {s: [q for q in load_split(s) if q["type"] in MH] for s in ("dev", "test")}
    allq = qs["dev"] + qs["test"]
    origin = ["dev"] * len(qs["dev"]) + ["test"] * len(qs["test"])
    parse = {}
    for s in ("dev", "test"):
        res = [(parse_path(q, graph, corpus.gazetteer), q) for q in qs[s]]
        parse[s] = dict(
            n=len(res),
            anchor_correct=sum(a == gold_anchor(q) for (a, _, _), q in res),
            path_exact=sum(a == gold_anchor(q) and st == q["query"]["steps"] for (a, st, _), q in res),
            hop_count_correct=sum(len(st) == len(q["query"]["steps"]) for (_, st, _), q in res),
            by_type={t: [sum(a == gold_anchor(q) and st == q["query"]["steps"] for (a, st, _), q in res
                             if q["type"] == t), sum(q["type"] == t for q in qs[s])] for t in MH},
            failures=[dict(id=q["id"], question=q["question"], parsed=st, gold=q["query"]["steps"])
                      for (a, st, _), q in res if not (a == gold_anchor(q) and st == q["query"]["steps"])])
    draws = [13, 14, 15, 16, 17]
    graphs = {(c, d): graph.corrupted(p, drop, d) for c, p, drop in conditions for d in draws}
    curves, per_q = {}, []
    sanity = {}
    for base, scorer in scorers.items():
        for path in ("parsed", "gold"):
            for cname, _, _ in conditions:
                for k in (10, 20):
                    fs = np.zeros(len(allq))
                    bridge_ok = np.zeros(len(allq))
                    for d in draws:
                        r = TypedGraphRetriever(corpus, scorer, graphs[(cname, d)], path=path)
                        for i, q in enumerate(allq):
                            out = r.retrieve(q, k)
                            got = set(out["docs"])
                            fs[i] += all(got & {corpus.idx[x] for x in g} for g in q["evidence_groups"])
                            bridge_ok[i] += out["bridges"] == q["bridge_entities"]
                    fs /= len(draws)
                    bridge_ok /= len(draws)
                    key = f"{base}/{path}/{cname}/k{k}"
                    curves[key] = {}
                    for t in MH:
                        for scope in ("devtest", "test"):
                            sel = [i for i, q in enumerate(allq) if q["type"] == t and (scope == "devtest" or origin[i] == "test")]
                            curves[key][f"{t}/{scope}"] = dict(
                                n=len(sel), full_support=float(fs[sel].mean()), ci95=rng_ci(fs[sel]),
                                bridge_exact=float(bridge_ok[sel].mean()))
                    per_q += [dict(key=key, id=q["id"], type=q["type"], origin=origin[i], full_support=float(fs[i]),
                                   bridge_exact=float(bridge_ok[i])) for i, q in enumerate(allq)]
                    if base == "hybrid" and path == "gold" and cname == "p1.0":
                        ob = OracleBridge(corpus, scorer, merge_scheme="interleave")
                        same = sum(set(ob.retrieve(q, k)["docs"]) == set(
                            TypedGraphRetriever(corpus, scorer, graphs[(cname, 13)], path="gold").retrieve(q, k)["docs"])
                            for q in allq)
                        sanity[f"k{k}"] = f"{same}/{len(allq)} questions retrieve the same docs as oracle-bridge (interleave)"
    # reference: best deployable round-1 system on the same questions (frozen per-question outputs)
    ref = {}
    for k in (10, 20):
        for t in MH:
            for scope in ("devtest", "test"):
                best = None
                for s in ROUND1:
                    rows = []
                    for split in (("dev", "test") if scope == "devtest" else ("test",)):
                        rows += [r for r in load_jsonl(RESULTS / main_runs[split] / "per_question" / f"{s}_k{k}.jsonl")
                                 if r["type"] == t]
                    v = float(np.mean([r["full_support"] for r in rows]))
                    if best is None or v > best[1]:
                        best = (s, v)
                ref[f"{t}/{scope}/k{k}"] = dict(system=best[0], full_support=best[1])
    rid = new_run_id(day, run_name)
    edge_counts = dict(n_typed_edges=len(graph.edges),
                       relations=sorted({r for _, r, _ in graph.edges}))
    metrics = dict(label=f"ORACLE DIAGNOSTIC (gold typed graph from world.json; upper bound, not a method); {tag}",
                   parse_accuracy=parse, curves=curves, best_round1_system_reference=ref, sanity_check=sanity,
                   graph=edge_counts, draws=draws,
                   note="parser rules written from dev questions only; dev parse accuracy is optimistic")
    write_run(rid, dict(conditions=conditions, draws=draws, merge="interleave (equal slots per hop)",
                        bases=list(scorers), ks=[10, 20], questions="dev+test multi-hop (60 MH2, 40 MH3)"),
              metrics, dict(per_question=per_q))
    c = curves
    log_run(rid, CMD, f"ORACLE DIAGNOSTIC, {tag}: gold typed graph + regex path parse; conditions "
            f"{[c for c, _, _ in conditions]}; 5 draws; dev+test multi-hop",
            f"parse exact dev {parse['dev']['path_exact']}/{parse['dev']['n']}, test {parse['test']['path_exact']}/"
            f"{parse['test']['n']}; hybrid/parsed devtest MH2 k10 " + ", ".join(
                f"{cn}={c[f'hybrid/parsed/{cn}/k10']['multi_hop_2/devtest']['full_support']:.3f}" for cn, _, _ in conditions)
            + "; MH3 k10 " + ", ".join(
                f"{cn}={c[f'hybrid/parsed/{cn}/k10']['multi_hop_3/devtest']['full_support']:.3f}" for cn, _, _ in conditions)
            + f"; sanity {sanity}")
    return rid, metrics


# ------------------------------------------------------------------ item 2: graph_local without the neighbor cap

def true_pairs(world):
    """Ground-truth relation pairs as defined in data/scripts/eval_graph.py (evaluation only)."""
    rel = {"reports_to", "member_of", "leads_team", "team_in_dept", "heads_dept", "owns_project", "leads_project",
           "project_member", "depends_on", "decision_by"}
    return {frozenset(f["entities"]) for f in world["facts"] if f["type"] in rel and len(set(f["entities"])) == 2}


def graph_local_nocap(corpus, hybrid, cfg, day, prefix=None, tag=None):
    tp = true_pairs(load_world())
    out = {}
    for split in ("dev", "test"):
        systems = {f"graph_local_allnb_w{w}": GraphLocal(corpus, hybrid, **dict(cfg["graph_local"], min_weight=w,
                                                                             max_neighbors=None)) for w in (1, 3, 8)}
        m, pq = eval_systems(systems, split, [10, 20], corpus)
        for name in systems:
            w = int(name.rsplit("_w", 1)[1])
            used, per_q = set(), []
            for r in pq[f"{name}_k10"]:
                if r["type"] not in ANSWERABLE:
                    continue
                e = {frozenset((s, n)) for s in r.get("seeds", []) for n in r.get("neighbors", [])
                     if corpus.edges.get(s, {}).get(n, 0) >= w}
                used |= e
                if e:
                    per_q.append(len(e & tp) / len(e))
            m[name]["edges_used"] = dict(unique_edges=len(used), precision_micro=len(used & tp) / len(used) if used else None,
                                         precision_mean_per_question=float(np.mean(per_q)) if per_q else None,
                                         questions_with_edges=len(per_q))
        rid = new_run_id(day, rid_for(split, "graph_local_nocap", prefix))
        write_run(rid, dict(split=split, base=cfg["graph_local"], max_neighbors=None, min_weights=[1, 3, 8]), m, pq)
        log_run(rid, CMD, f"{split_tag(split, tag)}graph_local, no neighbor cap, min_weight 1/3/8, {split}",
                "; ".join(f"w{n.rsplit('_w', 1)[1]}: FS@10={m[n]['k10']['overall']['full_support']:.3f} "
                          f"docs={m[n]['k10']['overall']['examined']:.0f} edge precision={m[n]['edges_used']['precision_micro']:.3f}"
                          for n in systems))
        out[split] = (rid, m)
    return out


# ------------------------------------------------------------------ items 3-4: new baselines and PPR

def new_systems(corpus, bm25, dense, cfg, day, prefix=None, tag=None, main_runs=FROZEN_MAIN):
    hybrid = Hybrid(bm25, dense, cfg["k_rrf"])
    bge = DenseBGE(corpus)
    systems = dict(
        ce_rerank=CrossEncoderRerank(corpus, hybrid, pool=50),
        dense_bge=FlatSystem(bge),
        ppr=PPR(corpus, hybrid, damping=0.5),
        graph_local_bm25=GraphLocal(corpus, bm25, **cfg["graph_local"]),
        agentic_iter_bm25=AgenticIter(corpus, bm25, **cfg["agentic_iter"]),
    )
    for q in load_split("dev")[:3]:
        systems["ce_rerank"].retrieve(q, 10)
        bge.scores(q["question"])
    res = {}
    for split in ("dev", "test"):
        m, pq = eval_systems(systems, split, [5, 10, 20], corpus)
        rid = new_run_id(day, rid_for(split, "round2_systems", prefix))
        write_run(rid, dict(split=split, systems=NEW, ce=dict(model=CE_MODEL, revision=CE_REVISION, pool=50,
                                                              first_stage="hybrid"),
                            dense_bge=dict(model=BGE_MODEL, revision=BGE_REVISION, query_prefix=True),
                            ppr=dict(damping=0.5, tol=1e-10, seeds="gazetteer-linked; else seed_ref doc entities; "
                                                                   "else hybrid fallback", tie_break="hybrid"),
                            frozen=dict(graph_local=cfg["graph_local"], agentic_iter=cfg["agentic_iter"])), m, pq)
        log_run(rid, CMD, f"{split_tag(split, tag)}round-2 systems on {split}, k in {{5,10,20}}",
                "; ".join(f"{s} FS@10={m[s]['k10']['overall']['full_support']:.3f} "
                          f"[{m[s]['k10']['overall']['full_support_ci95'][0]:.3f},{m[s]['k10']['overall']['full_support_ci95'][1]:.3f}]"
                          f" MH2={m[s]['k10']['multi_hop_2']['full_support']:.3f} docs={m[s]['k10']['overall']['examined']:.0f}"
                          for s in NEW))
        res[split] = (rid, m, pq)
    # rule 8: dev/test gaps > 0.2 on any type slice, with hybrid's gap on the same slice as a control
    hyb = {s: json.loads((RESULTS / main_runs[s] / "metrics.json").read_text())["systems"]["hybrid"]["k10"]
           for s in ("dev", "test")}
    flags = []
    for s in NEW:
        for t in ANSWERABLE:
            d = res["dev"][1][s]["k10"][t]["full_support"] - res["test"][1][s]["k10"][t]["full_support"]
            if abs(d) > 0.2:
                flags.append(dict(system=s, type=t, dev_minus_test=d,
                                  hybrid_dev_minus_test=hyb["dev"][t]["full_support"] - hyb["test"][t]["full_support"]))
    gap_path = RESULTS / res["test"][0] / "dev_test_gap_check.json"
    gap_path.write_text(json.dumps(flags, indent=1))
    return res, flags


# ------------------------------------------------------------------ item 5: routing ceilings

def routing_ceilings(round2_test_run, day):
    out = {}
    for k in (10, 20):
        rows = {s: load_jsonl(RESULTS / FROZEN_MAIN["test"] / "per_question" / f"{s}_k{k}.jsonl") for s in ROUND1}
        rows.update({s: load_jsonl(RESULTS / round2_test_run / "per_question" / f"{s}_k{k}.jsonl") for s in NEW})
        for name, pool in (("round1", ROUND1), ("round1+round2", ROUND1 + NEW)):
            ans = {s: [r for r in rows[s] if r["type"] in ANSWERABLE] for s in pool}
            ids = [r["id"] for r in ans[pool[0]]]
            for s in pool:
                assert [r["id"] for r in ans[s]] == ids
            types = [r["type"] for r in ans[pool[0]]]
            best_t, fs_t, ex_t = {}, np.zeros(len(ids)), np.zeros(len(ids))
            for t in ANSWERABLE:
                sel = [i for i, ty in enumerate(types) if ty == t]
                best_t[t] = max(pool, key=lambda s: (np.mean([ans[s][i]["full_support"] for i in sel]),
                                                     -np.mean([ans[s][i]["examined"] for i in sel])))
                for i in sel:
                    fs_t[i] = ans[best_t[t]][i]["full_support"]
                    ex_t[i] = ans[best_t[t]][i]["examined"]
            anyq = np.array([max(ans[s][i]["full_support"] for s in pool) for i in range(len(ids))])
            bidx = bootstrap_indices(types)
            out[f"{name}/k{k}"] = dict(
                per_type_best_system=dict(choice=best_t, full_support=float(fs_t.mean()), ci95=ci(fs_t, bidx["overall"]),
                                          docs_examined=float(ex_t.mean()),
                                          by_type={t: float(fs_t[[i for i, ty in enumerate(types) if ty == t]].mean())
                                                   for t in ANSWERABLE}),
                any_system=dict(full_support=float(anyq.mean()), ci95=ci(anyq, bidx["overall"]),
                                by_type={t: float(anyq[[i for i, ty in enumerate(types) if ty == t]].mean())
                                         for t in ANSWERABLE}),
                best_single_system=max(((s, float(np.mean([r["full_support"] for r in ans[s]]))) for s in pool),
                                       key=lambda x: x[1]))
    rid = new_run_id(day, "posthoc_routing_ceilings")
    write_run(rid, dict(source=[FROZEN_MAIN["test"], round2_test_run], pools=dict(round1=ROUND1, round2=NEW)),
              dict(label="ORACLE DIAGNOSTIC (selection uses gold type / per-question outcome on test); POST-HOC", **out))
    log_run(rid, CMD, "ORACLE DIAGNOSTIC, POST-HOC: routing ceilings from saved per-question outputs (test)",
            "; ".join(f"{k}: per-type best={v['per_type_best_system']['full_support']:.3f} "
                      f"(docs {v['per_type_best_system']['docs_examined']:.1f}), any-system={v['any_system']['full_support']:.3f}"
                      for k, v in out.items()))
    return rid, out


# ------------------------------------------------------------------ item 6: oracle-bridge merge variants

def oracle_bridge_merges(corpus, hybrid, day, prefix=None, tag=None):
    systems = {f"oracle_bridge_{m}": OracleBridge(corpus, hybrid, merge_scheme=m)
               for m in ("step1_first", "rrf", "interleave")}
    res = {}
    for split in ("dev", "test"):
        m, pq = eval_systems(systems, split, [10, 20], corpus)
        rid = new_run_id(day, rid_for(split, "oracle_bridge_merges", prefix))
        write_run(rid, dict(label="ORACLE DIAGNOSTIC (gold bridge_entities)", merges=list(systems), split=split), m, pq)
        log_run(rid, CMD, f"ORACLE DIAGNOSTIC, {split_tag(split, tag)}oracle-bridge with step1_first / rrf / "
                f"interleave merges, {split}, k in {{10,20}}",
                "; ".join(f"{s.removeprefix('oracle_bridge_')} MH2 k10={m[s]['k10']['multi_hop_2']['full_support']:.3f} "
                          f"k20={m[s]['k20']['multi_hop_2']['full_support']:.3f} MH3 k10={m[s]['k10']['multi_hop_3']['full_support']:.3f} "
                          f"k20={m[s]['k20']['multi_hop_3']['full_support']:.3f}" for s in systems))
        res[split] = (rid, m)
    return res


def main():
    if "--report-only" in sys.argv:
        from src.report import round2_outputs
        round2_outputs()
        return
    day = dt.date.today().strftime("%Y%m%d")
    cfg = json.loads((EXP / "configs" / "frozen.json").read_text())
    corpus = Corpus()
    bm25, dense = BM25(corpus), Dense(corpus)
    hybrid = Hybrid(bm25, dense, cfg["k_rrf"])

    typed_rid, _ = typed_graph_oracle(corpus, dict(hybrid=CachedScorer(hybrid), bm25=CachedScorer(bm25)), day)
    graph_local_nocap(corpus, hybrid, cfg, day)
    res, flags = new_systems(corpus, bm25, dense, cfg, day)
    print("dev/test gap flags (>0.2):", json.dumps(flags, indent=1))
    routing_ceilings(res["test"][0], day)
    oracle_bridge_merges(corpus, hybrid, day)

    from src.report import round2_outputs
    round2_outputs()


if __name__ == "__main__":
    main()
