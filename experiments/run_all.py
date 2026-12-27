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
"""Retrieval-stage pilot: dev tuning, frozen test run, edge-weight ablation, tables and figures.

Usage: uv run experiments/run_all.py            (everything)
       uv run experiments/run_all.py --stage dev (dev tuning only; writes experiments/configs/frozen.json)
"""
import argparse
import datetime as dt
import hashlib
import itertools
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.agentic import AgenticIter  # noqa: E402
from src.common import ANSWERABLE, EXP, ROOT, Corpus, load_jsonl, load_split  # noqa: E402
from src.diagnostics import OracleBridge  # noqa: E402
from src.flat import BM25, DENSE_MODEL, DENSE_REVISION, Dense, FlatSystem, Hybrid  # noqa: E402
from src.graph_local import GraphLocal  # noqa: E402
from src.metrics import bootstrap_indices, ci, score_question, summarize  # noqa: E402
from src.router import Router, classify, coarse  # noqa: E402

SYSTEMS = ["bm25", "dense", "hybrid", "graph_local", "agentic_iter", "router", "router_oracle"]
KS = [5, 10, 20]
RESULTS = EXP / "results"
CONFIGS = EXP / "configs"


class CachedScorer:
    """Memoizes query scores during dev grid search only (test latency is measured uncached)."""

    def __init__(self, scorer):
        self.scorer, self.cache = scorer, {}

    def scores(self, query):
        if query not in self.cache:
            self.cache[query] = self.scorer.scores(query)
        return self.cache[query]


def code_hash():
    h = hashlib.sha256()
    for p in sorted((EXP / "src").glob("*.py")) + [Path(__file__)]:
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_head():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "experiments/src", "experiments/run_all.py"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def make_systems(cfg, corpus, bm25, dense, hybrid):
    gl = GraphLocal(corpus, hybrid, **cfg["graph_local"])
    ag = AgenticIter(corpus, hybrid, **cfg["agentic_iter"])
    base = dict(bm25=FlatSystem(bm25), dense=FlatSystem(dense), hybrid=FlatSystem(hybrid), graph_local=gl,
                agentic_iter=ag)
    base["router"] = Router(base, cfg["router_mapping"])
    base["router_oracle"] = Router(base, cfg["router_mapping"], oracle=True)
    return base


def run_system(system, qs, k, corpus):
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        out = system.retrieve(q, k)
        lat = (time.perf_counter() - t0) * 1000
        ids = [corpus.ids[i] for i in out["docs"]]
        row = dict(id=q["id"], type=q["type"], retrieved=ids, calls=out["calls"], examined=out["examined"],
                   latency_ms=lat)
        for key in ("steps", "trace", "seeds", "neighbors", "fallback", "route", "routed_to"):
            if key in out:
                row[key] = out[key]
        if q["type"] != "unanswerable":
            row.update(score_question(q, ids))
        rows.append(row)
    return rows


def new_run_id(day, name):
    rid, n = f"{day}_{name}", 2
    while (RESULTS / rid).exists():
        rid, n = f"{day}_{name}_r{n}", n + 1
    return rid


def fs(rows):
    return summarize(rows)["overall"]


# ---------------------------------------------------------------- dev tuning

def tune_dev(corpus, bm25, dense, run_id):
    hybrid = CachedScorer(Hybrid(bm25, dense))
    dev = load_split("dev")
    ans = [q for q in dev if q["type"] in ANSWERABLE]
    k = 10
    log = dict(graph_local=[], agentic_iter=[])

    def key(m):
        return (-m["full_support"], -m["group_recall"], m["examined"])

    best_gl = None
    for w, n, re_ in itertools.product([1, 2, 3, 5, 8], [5, 10, 20, None], [False, True]):
        p = dict(min_weight=w, max_neighbors=n, ref_entities=re_)
        m = fs(run_system(GraphLocal(corpus, hybrid, **p), ans, k, corpus))
        log["graph_local"].append(dict(params=p, **m))
        if best_gl is None or key(m) < key(best_gl[1]):
            best_gl = (p, m)

    best_ag = None
    for sf, rm, e, sch, ef in itertools.product([False, True], [1, 2, 3], [1, 2, 3, 5],
                                                 ["rrf", "interleave", "step1_first"], [None, 1, 2, 3]):
        p = dict(read_m=rm, max_new=e, merge_scheme=sch, edge_filter=ef, sentence_focus=sf)
        m = fs(run_system(AgenticIter(corpus, hybrid, **p), ans, k, corpus))
        log["agentic_iter"].append(dict(params=p, **m))
        if best_ag is None or key(m) < key(best_ag[1]):
            best_ag = (p, m)

    # router mapping: per gold coarse type on dev, pick the better structured system (ties -> fewer docs)
    per_type = {}
    for name, sysobj in [("graph_local", GraphLocal(corpus, hybrid, **best_gl[0])),
                         ("agentic_iter", AgenticIter(corpus, hybrid, **best_ag[0]))]:
        rows = run_system(sysobj, ans, k, corpus)
        for ct in ["multi_hop", "aggregation"]:
            rs = [r for r in rows if coarse(r["type"]) == ct]
            per_type.setdefault(ct, {})[name] = dict(full_support=float(np.mean([r["full_support"] for r in rs])),
                                                     examined=float(np.mean([r["examined"] for r in rs])))
    mapping = {"single_hop": "hybrid"}
    for ct, d in per_type.items():
        mapping[ct] = min(d, key=lambda s: (-d[s]["full_support"], d[s]["examined"]))

    frozen = dict(k_main=10, ks=KS, k_rrf=60, dense_model=DENSE_MODEL, dense_revision=DENSE_REVISION,
                  bm25=dict(k1=1.5, b=0.75), graph_local=best_gl[0], agentic_iter=best_ag[0],
                  router_mapping=mapping, bootstrap=dict(n=1000, seed=13), tuned_on="dev", tuned_at_k=10)
    out = RESULTS / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(json.dumps(log, indent=1))
    (out / "router_mapping_dev.json").write_text(json.dumps(per_type, indent=1))
    CONFIGS.mkdir(parents=True, exist_ok=True)
    (CONFIGS / "frozen.json").write_text(json.dumps(frozen, indent=1))
    shutil.copy(CONFIGS / "frozen.json", out / "config.json")
    headline = dict(graph_local_best=best_gl, agentic_iter_best=best_ag, router_mapping=mapping)
    (out / "metrics.json").write_text(json.dumps(headline, indent=1))
    return frozen, headline


# ---------------------------------------------------------------- evaluation runs

def evaluate(split, cfg, corpus, bm25, dense, run_id, systems=SYSTEMS, ks=KS, label_overrides=None):
    hybrid = Hybrid(bm25, dense, cfg["k_rrf"])
    sysobjs = make_systems(cfg, corpus, bm25, dense, hybrid)
    if label_overrides:
        ctor = dict(graph_local=GraphLocal, agentic_iter=AgenticIter, oracle_bridge=OracleBridge)
        sysobjs = {label: ctor[base](corpus, hybrid, **p) for label, (base, p) in label_overrides.items()}
        systems = list(label_overrides)
    qs = load_split(split)
    for q in qs[:5]:  # warm-up (model graph, caches) before timing
        hybrid.scores(q["question"])
    out = RESULTS / run_id
    (out / "per_question").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, split=split, systems=systems, ks=ks,
                                                     overrides=label_overrides), indent=1))
    metrics = dict(split=split, n_questions=len(qs),
                   n_answerable=sum(q["type"] in ANSWERABLE for q in qs),
                   n_unanswerable_excluded=sum(q["type"] == "unanswerable" for q in qs), systems={})
    ans_types = [q["type"] for q in qs if q["type"] in ANSWERABLE]
    bidx = bootstrap_indices(ans_types, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    fs10 = {}
    for name in systems:
        metrics["systems"][name] = {}
        for k in ks:
            rows = run_system(sysobjs[name], qs, k, corpus)
            with open(out / "per_question" / f"{name}_k{k}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            m = summarize(rows)
            if k == 10:
                ar = [r for r in rows if r["type"] in ANSWERABLE]
                v = [r["full_support"] for r in ar]
                fs10[name] = np.asarray(v)
                for t in ANSWERABLE + ["overall"]:
                    m[t]["full_support_ci95"] = ci(v, bidx[t])
                if any("steps" in r for r in ar):
                    m["steps_hist"] = {str(s): sum(r.get("steps") == s for r in ar) for s in (1, 2, 3)}
                if "route" in rows[0]:
                    m["routed_to"] = {s: sum(r["routed_to"] == s for r in ar) for s in set(r["routed_to"] for r in ar)}
            metrics["systems"][name][f"k{k}"] = m
    # paired differences at k=10
    diffs = {}
    pairs = [("graph_local", "hybrid"), ("agentic_iter", "hybrid"), ("graph_local", "bm25"), ("agentic_iter", "bm25"),
             ("router", "router_oracle"), ("router", "agentic_iter"), ("router", "hybrid")]
    for a, b in pairs:
        if a in fs10 and b in fs10:
            d = fs10[a] - fs10[b]
            diffs[f"{a}-{b}"] = {}
            for t in ANSWERABLE + ["overall"]:
                sel = [i for i, ty in enumerate(ans_types) if t == "overall" or ty == t]
                diffs[f"{a}-{b}"][t] = dict(mean=float(d[sel].mean()), ci95=ci(d, bidx[t]))
    metrics["paired_diff_full_support_k10"] = diffs
    # router classifier accuracy
    gold = [coarse(q["type"]) for q in qs if q["type"] in ANSWERABLE]
    pred = [classify(q["question"]) for q in qs if q["type"] in ANSWERABLE]
    labels = ["single_hop", "multi_hop", "aggregation"]
    metrics["router_classifier"] = dict(
        accuracy=float(np.mean([g == p for g, p in zip(gold, pred)])), n=len(gold),
        confusion={g: {p: sum(1 for a, b in zip(gold, pred) if a == g and b == p) for p in labels} for g in labels},
        unanswerable_predicted={p: sum(classify(q["question"]) == p for q in qs if q["type"] == "unanswerable")
                                for p in labels})
    # weak abstention signal: top-1 raw scores
    ab = {}
    for nm, sc in (("bm25_top1", bm25), ("dense_top1_cosine", dense)):
        a = [float(sc.scores(q["question"]).max()) for q in qs if q["type"] in ANSWERABLE]
        u = [float(sc.scores(q["question"]).max()) for q in qs if q["type"] == "unanswerable"]
        auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in u])) if u else None
        ab[nm] = dict(answerable_mean=float(np.mean(a)), unanswerable_mean=float(np.mean(u)) if u else None,
                      auroc_answerable_vs_unanswerable=auc)
    metrics["abstention_signal"] = ab
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def posthoc_paired(run_dir, k, pairs, n_boot=1000, seed=13):
    """Paired bootstrap differences in full support at budget k, from saved per-question outputs (no re-retrieval)."""
    rows = {s: [r for r in load_jsonl(run_dir / "per_question" / f"{s}_k{k}.jsonl") if r["type"] in ANSWERABLE]
            for s in {x for p in pairs for x in p}}
    types = [r["type"] for r in next(iter(rows.values()))]
    bidx = bootstrap_indices(types, n_boot, seed)
    out = {}
    for a, b in pairs:
        assert [r["id"] for r in rows[a]] == [r["id"] for r in rows[b]]
        d = np.array([x["full_support"] - y["full_support"] for x, y in zip(rows[a], rows[b])])
        out[f"{a}-{b}"] = {t: dict(mean=float(d[[i for i, ty in enumerate(types) if t == "overall" or ty == t]].mean()),
                                   ci95=ci(d, bidx[t])) for t in ANSWERABLE + ["overall"]}
    return out


# ---------------------------------------------------------------- logging

def log_run(run_id, command, cfg_note, headline):
    path = EXP / "RUN_LOG.md"
    if not path.exists():
        path.write_text("# Run log\n\nOne entry per run. All runs are local CPU (Apple M3 Pro), cost 0 USD. "
                        "Numbers below are copied by `run_all.py` from `experiments/results/<run_id>/metrics.json`.\n")
    entry = (f"\n## {run_id}\n\n- date: {dt.datetime.now().isoformat(timespec='seconds')}\n"
             f"- git HEAD: {git_head()}; code hash (sha256 of experiments/src/*.py + run_all.py): {code_hash()}\n"
             f"- command: `{command}`\n- config: {cfg_note}\n- cost: 0 USD (local, offline)\n"
             f"- headline: {headline}\n")
    with open(path, "a") as f:
        f.write(entry)


def headline_eval(m, systems):
    parts = []
    for s in systems:
        o = m["systems"][s]["k10"]["overall"]
        parts.append(f"{s} FS@10={o['full_support']:.3f} [{o['full_support_ci95'][0]:.3f},"
                     f"{o['full_support_ci95'][1]:.3f}] docs={o['examined']:.1f}")
    return "; ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "dev", "test", "ablation", "diag", "report"], default="all")
    args = ap.parse_args()
    cmd = "uv run experiments/run_all.py" + (f" --stage {args.stage}" if args.stage != "all" else "")
    day = dt.date.today().strftime("%Y%m%d")

    if args.stage != "report":
        t0 = time.perf_counter()
        corpus = Corpus()
        bm25 = BM25(corpus)
        dense = Dense(corpus)
        index_s = time.perf_counter() - t0
        print(f"index build {index_s:.1f}s")

    if args.stage in ("all", "dev"):
        rid = new_run_id(day, "dev_tune")
        frozen, head = tune_dev(corpus, bm25, dense, rid)
        log_run(rid, cmd, "grid search on dev (k=10); frozen to experiments/configs/frozen.json",
                f"graph_local best {head['graph_local_best'][0]} FS@10={head['graph_local_best'][1]['full_support']:.3f}; "
                f"agentic_iter best {head['agentic_iter_best'][0]} FS@10={head['agentic_iter_best'][1]['full_support']:.3f}; "
                f"router mapping {head['router_mapping']}")
        print(json.dumps(head, indent=1))
        rid = new_run_id(day, "dev_main")
        m = evaluate("dev", frozen, corpus, bm25, dense, rid)
        m["index_build_s"] = index_s
        log_run(rid, cmd, "frozen.json on dev, all systems, k in {5,10,20}", headline_eval(m, SYSTEMS))

    if args.stage in ("all", "test"):
        cfg = json.loads((CONFIGS / "frozen.json").read_text())
        rid = new_run_id(day, "test_main")
        m = evaluate("test", cfg, corpus, bm25, dense, rid)
        m["index_build_s"] = index_s
        (RESULTS / rid / "metrics.json").write_text(json.dumps(m, indent=1))
        log_run(rid, cmd, "frozen.json on test (single frozen run), all systems, k in {5,10,20}",
                headline_eval(m, SYSTEMS) + f"; router classifier acc={m['router_classifier']['accuracy']:.3f}")
    if args.stage in ("all", "test", "ablation"):
        cfg = json.loads((CONFIGS / "frozen.json").read_text())
        rid = new_run_id(day, "test_ablation_edges")
        ov = {}
        for w in (1, 3):
            ov[f"graph_local_w{w}"] = ("graph_local", dict(cfg["graph_local"], min_weight=w))
            ov[f"graph_local_allnb_w{w}"] = ("graph_local", dict(cfg["graph_local"], min_weight=w, max_neighbors=None))
            ov[f"agentic_iter_w{w}"] = ("agentic_iter", dict(cfg["agentic_iter"], edge_filter=w))
        m = evaluate("test", cfg, corpus, bm25, dense, rid, ks=[10], label_overrides=ov)
        log_run(rid, cmd, "frozen.json on test; graph_local min_weight 1 vs 3 (frozen 5-neighbor cap, and no cap: "
                "allnb), agentic_iter edge_filter 1 vs 3",
                headline_eval(m, list(ov)))

    if args.stage in ("all", "test", "diag"):
        cfg = json.loads((CONFIGS / "frozen.json").read_text())
        from src.report import latest
        main_dir = latest("test_main")
        pairs = [("agentic_iter", "bm25"), ("agentic_iter", "hybrid"), ("graph_local", "bm25"),
                 ("graph_local", "hybrid"), ("router", "router_oracle"), ("router", "agentic_iter"),
                 ("router", "bm25")]
        post = {f"k{k}": posthoc_paired(main_dir, k, pairs) for k in (5, 20)}
        (main_dir / "posthoc_paired_k5_k20.json").write_text(json.dumps(post, indent=1))
        ov = dict(oracle_bridge=("oracle_bridge", dict(merge_scheme=cfg["agentic_iter"]["merge_scheme"])))
        for split in ("dev", "test"):
            rid = new_run_id(day, f"{split}_diag_oracle_bridge")
            m = evaluate(split, cfg, corpus, bm25, dense, rid, ks=[10, 20], label_overrides=ov)
            o = m["systems"]["oracle_bridge"]
            log_run(rid, cmd, f"DIAGNOSTIC (uses gold bridge_entities; not a system) on {split}, k in {{10,20}}",
                    "; ".join(f"k{k} " + " ".join(f"{t}={o[f'k{k}'][t]['full_support']:.3f}"
                                                  for t in ANSWERABLE + ['overall']) for k in (10, 20)))
        log_run(main_dir.name + " (post-hoc)", cmd, f"paired bootstrap at k=5,20 from {main_dir.name}/per_question",
                "; ".join(f"{p} k20 MH2 diff={post['k20'][p]['multi_hop_2']['mean']:+.3f} "
                          f"[{post['k20'][p]['multi_hop_2']['ci95'][0]:+.3f},{post['k20'][p]['multi_hop_2']['ci95'][1]:+.3f}]"
                          for p in ("agentic_iter-bm25", "agentic_iter-hybrid")))

    if args.stage in ("all", "test", "diag", "report"):
        from src.report import make_report
        make_report()


if __name__ == "__main__":
    main()
