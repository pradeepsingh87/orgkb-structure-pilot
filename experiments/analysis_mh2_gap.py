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
"""Supplementary analysis of the agentic_iter multi_hop_2 dev/test gap (does not touch the frozen test run).

1. Per-template / per-relation-chain full_support@10 for bm25, hybrid, agentic_iter on dev and test, read from
   the frozen runs' per-question files, plus split composition.
2. Control: agentic_iter with its untuned constructor defaults on dev and test.
3. Supplementary robustness analysis: 5-fold cross-validation over dev+test of the agentic_iter tuning grid
   (folds stratified by type and template, seed 13): tune on 4 folds, evaluate on the held-out fold.

Usage: uv run experiments/analysis_mh2_gap.py
"""
import datetime as dt
import itertools
import json
import random
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import CachedScorer, RESULTS, evaluate, log_run, new_run_id, run_system  # noqa: E402
from src.agentic import AgenticIter  # noqa: E402
from src.common import ANSWERABLE, EXP, Corpus, load_jsonl, load_split  # noqa: E402
from src.flat import BM25, Dense, FlatSystem, Hybrid  # noqa: E402

MAIN = {"dev": "20261111_dev_main_r2", "test": "20261111_test_main"}
SYS = ["bm25", "hybrid", "agentic_iter"]
GRID = [dict(read_m=rm, max_new=e, merge_scheme=sch, edge_filter=ef, sentence_focus=sf)
        for sf, rm, e, sch, ef in itertools.product([False, True], [1, 2, 3], [1, 2, 3, 5],
                                                     ["rrf", "interleave", "step1_first"], [None, 1, 2, 3])]
DEFAULT = dict(read_m=2, max_new=3, merge_scheme="rrf", edge_filter=None, sentence_focus=False)


def fisher_greater(a, n1, b, n2):
    """One-sided Fisher exact p-value that rate a/n1 exceeds b/n2."""
    k, n = a + b, n1 + n2
    return sum(comb(n1, x) * comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / comb(n, k)


def breakdown():
    out = {"by_template": {}, "composition": {}, "shared_templates": {}, "fisher_dev_gt_test": {}}
    for t in ("multi_hop_2", "multi_hop_3"):
        cells = defaultdict(lambda: defaultdict(list))
        for split, run in MAIN.items():
            qs = [q for q in load_split(split) if q["type"] == t]
            res = {s: {r["id"]: r for r in load_jsonl(RESULTS / run / "per_question" / f"{s}_k10.jsonl")} for s in SYS}
            out["composition"][f"{t}/{split}"] = dict(
                n=len(qs), hard=sum(q["difficulty"] == "hard" for q in qs),
                any_single_doc_hop=sum(any(len(g) == 1 for g in q["evidence_groups"]) for q in qs),
                n_templates=len({q["template"] for q in qs}))
            for q in qs:
                chain = "+".join(f"{r}:{d}" for r, d in q["query"]["steps"])
                for s in SYS:
                    cells[(q["template"], chain)][f"{split}/{s}"].append(res[s][q["id"]]["full_support"])
        out["by_template"][t] = [dict(template=k[0], chain=k[1],
                                      **{f"{c}_n": len(v) for c, v in d.items() if c.endswith("/bm25")},
                                      **{c: float(np.mean(v)) for c, v in d.items()})
                                 for k, d in sorted(cells.items())]
        dev_t = {q["template"] for q in load_split("dev") if q["type"] == t}
        for s in SYS:
            counts = {}
            for split, run in MAIN.items():
                res = {r["id"]: r for r in load_jsonl(RESULTS / run / "per_question" / f"{s}_k10.jsonl")}
                qs = [q for q in load_split(split) if q["type"] == t and q["template"] in dev_t]
                counts[split] = [int(sum(res[q["id"]]["full_support"] for q in qs)), len(qs)]
            out["shared_templates"][f"{t}/{s}"] = counts
            out["fisher_dev_gt_test"][f"{t}/{s}/shared_templates"] = fisher_greater(*counts["dev"], *counts["test"])
    return out


def folds_of(questions, n_folds=5, seed=13):
    """Assign folds stratified by (type, template): shuffle within each template, then deal round-robin."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for q in questions:
        by[(q["type"], q["template"])].append(q["id"])
    fold, offset = {}, 0
    for key in sorted(by):
        ids = sorted(by[key])
        rng.shuffle(ids)
        for i, qid in enumerate(ids):
            fold[qid] = (offset + i) % n_folds
        offset += len(ids)
    return fold


def cross_validate(corpus, bm25, dense):
    hybrid = CachedScorer(Hybrid(bm25, dense))
    qs = [q for q in load_split("dev") + load_split("test") if q["type"] in ANSWERABLE]
    fold = folds_of(qs)
    ids = [q["id"] for q in qs]
    types = np.array([q["type"] for q in qs])
    f = np.array([fold[i] for i in ids])

    def vecs(rows):
        return (np.array([r["full_support"] for r in rows]), np.array([r["group_recall"] for r in rows]),
                np.array([r["examined"] for r in rows]))

    grid = [vecs(run_system(AgenticIter(corpus, hybrid, **p), qs, 10, corpus)) for p in GRID]
    base = {s: vecs(run_system(FlatSystem(sc), qs, 10, corpus))[0] for s, sc in (("bm25", bm25), ("hybrid", hybrid))}
    base["agentic_default"] = vecs(run_system(AgenticIter(corpus, hybrid, **DEFAULT), qs, 10, corpus))[0]
    per_fold = []
    for k in range(5):
        tr, te = f != k, f == k
        key = [(-g[0][tr].mean(), -g[1][tr].mean(), g[2][tr].mean()) for g in grid]
        best = min(range(len(GRID)), key=lambda i: key[i])
        rec = dict(fold=k, n_test=int(te.sum()), selected=GRID[best],
                   train_overall_fs=float(grid[best][0][tr].mean()))
        for t in ANSWERABLE + ["overall"]:
            m = te & ((types == t) if t != "overall" else True)
            rec[t] = dict(n=int(m.sum()), agentic_tuned=float(grid[best][0][m].mean()),
                          **{s: float(v[m].mean()) for s, v in base.items()})
        rec["mh2_train_fs_selected"] = float(grid[best][0][tr & (types == "multi_hop_2")].mean())
        per_fold.append(rec)
    summary = {}
    for t in ANSWERABLE + ["overall"]:
        summary[t] = {}
        for s in ["agentic_tuned", "agentic_default", "hybrid", "bm25"]:
            v = np.array([r[t][s] for r in per_fold])
            summary[t][s] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()),
                                 max=float(v.max()), per_fold=[float(x) for x in v])
        d = np.array([r[t]["agentic_tuned"] - r[t]["hybrid"] for r in per_fold])
        summary[t]["agentic_tuned_minus_hybrid"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)),
                                                        per_fold=[float(x) for x in d])
    # pooled held-out estimate (each question scored once, by the config tuned without it)
    pooled = np.zeros(len(qs))
    for r in per_fold:
        pooled[f == r["fold"]] = grid[GRID.index(r["selected"])][0][f == r["fold"]]
    summary["pooled_heldout_full_support"] = {t: float(pooled[(types == t) if t != "overall" else slice(None)].mean())
                                              for t in ANSWERABLE + ["overall"]}
    # does the dev/test gap persist for every system when each question is scored out-of-fold?
    dev_ids = {q["id"] for q in load_split("dev")}
    origin = np.array(["dev" if i in dev_ids else "test" for i in ids])
    frozen = json.loads((EXP / "configs" / "frozen.json").read_text())["agentic_iter"]
    vec = dict(agentic_cv_tuned=pooled, agentic_frozen_dev_tuned=grid[GRID.index(frozen)][0], **base)
    summary["by_origin_full_support"] = {}
    for t in ("multi_hop_2", "multi_hop_3", "overall"):
        tm = (types == t) if t != "overall" else np.ones(len(qs), bool)
        summary["by_origin_full_support"][t] = {
            s: {o: [int(v[tm & (origin == o)].sum()), int((tm & (origin == o)).sum())] for o in ("dev", "test")}
            for s, v in vec.items()}
    per_question = [dict(id=i, type=t, origin=o, fold=int(k), **{s: float(v[j]) for s, v in vec.items()})
                    for j, (i, t, o, k) in enumerate(zip(ids, types, origin, f))]
    mh2 = types == "multi_hop_2"
    summary["selection_bias_mh2"] = dict(
        mean_train_fs_of_selected=float(np.mean([r["mh2_train_fs_selected"] for r in per_fold])),
        mean_heldout_fs=summary["multi_hop_2"]["agentic_tuned"]["mean"],
        grid_mh2_fs_range_all_questions=[float(min(g[0][mh2].mean() for g in grid)),
                                         float(max(g[0][mh2].mean() for g in grid))])
    return dict(n_questions=len(qs), fold_sizes=[int((f == k).sum()) for k in range(5)],
                fold_assignment="stratified by (type, template), random.Random(13)", grid_size=len(GRID),
                objective="overall full_support@10 on training folds; ties: group_recall, then fewer docs examined",
                per_fold=per_fold, summary=summary), per_question


def main():
    day = dt.date.today().strftime("%Y%m%d")
    cmd = "uv run experiments/analysis_mh2_gap.py"
    corpus = Corpus()
    bm25, dense = BM25(corpus), Dense(corpus)
    cfg = json.loads((EXP / "configs" / "frozen.json").read_text())

    rid = new_run_id(day, "analysis_mh2_breakdown")
    (RESULTS / rid).mkdir(parents=True)
    b = breakdown()
    (RESULTS / rid / "metrics.json").write_text(json.dumps(b, indent=1))
    (RESULTS / rid / "config.json").write_text(json.dumps(dict(source_runs=MAIN, systems=SYS, k=10), indent=1))
    sh = b["shared_templates"]
    log_run(rid, cmd, f"SUPPLEMENTARY: per-template breakdown read from {MAIN['dev']} and {MAIN['test']} (no retrieval)",
            "; ".join(f"MH2 shared templates {s}: dev {sh[f'multi_hop_2/{s}']['dev'][0]}/{sh[f'multi_hop_2/{s}']['dev'][1]}"
                      f" vs test {sh[f'multi_hop_2/{s}']['test'][0]}/{sh[f'multi_hop_2/{s}']['test'][1]}"
                      f" (Fisher p={b['fisher_dev_gt_test'][f'multi_hop_2/{s}/shared_templates']:.4f})" for s in SYS))

    for split in ("dev", "test"):
        rid = new_run_id(day, f"{split}_control_agentic_default")
        ov = dict(agentic_iter_default=("agentic_iter", DEFAULT))
        m = evaluate(split, cfg, corpus, bm25, dense, rid, ks=[10], label_overrides=ov)
        k10 = m["systems"]["agentic_iter_default"]["k10"]
        log_run(rid, cmd, f"CONTROL: agentic_iter untuned defaults {DEFAULT} on {split}, k=10",
                " ".join(f"{t}={k10[t]['full_support']:.3f}" for t in ANSWERABLE + ["overall"]))

    rid = new_run_id(day, "supp_cv5_agentic")
    (RESULTS / rid).mkdir(parents=True)
    cv, per_q = cross_validate(corpus, bm25, dense)
    (RESULTS / rid / "metrics.json").write_text(json.dumps(cv, indent=1))
    with open(RESULTS / rid / "per_question_heldout.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in per_q)
    (RESULTS / rid / "config.json").write_text(json.dumps(dict(grid=GRID, default=DEFAULT, k=10, folds=5, seed=13,
                                                               split="dev+test answerable"), indent=1))
    s = cv["summary"]
    log_run(rid, cmd, "SUPPLEMENTARY ROBUSTNESS ANALYSIS (not the frozen test result): 5-fold CV over dev+test, "
            f"agentic_iter grid of {len(GRID)} configs, k=10",
            "; ".join(f"MH2 {n} mean={s['multi_hop_2'][n]['mean']:.3f} sd={s['multi_hop_2'][n]['sd']:.3f}"
                      for n in ("agentic_tuned", "agentic_default", "hybrid", "bm25"))
            + f"; overall agentic_tuned mean={s['overall']['agentic_tuned']['mean']:.3f}, "
              f"hybrid mean={s['overall']['hybrid']['mean']:.3f}; MH2 out-of-fold dev-origin/test-origin: "
            + ", ".join(f"{n} {v['dev'][0]}/{v['dev'][1]} vs {v['test'][0]}/{v['test'][1]}"
                        for n, v in s["by_origin_full_support"]["multi_hop_2"].items()))
    print(json.dumps(dict(shared=b["shared_templates"], fisher=b["fisher_dev_gt_test"], cv=s), indent=1))


if __name__ == "__main__":
    main()
