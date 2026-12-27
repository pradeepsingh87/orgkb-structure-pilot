# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2"]
# ///
"""GOLD-LABEL DIAGNOSTIC (not a method): how often is the true partner the top typed co-mention neighbor?

For every hop of every multi-hop question, start from the GOLD source entity of that hop, take its co-mention
neighbors of the gold target's type (excluding gold nodes already on the path), and rank them as typed_walk does:
edge weight descending, ties to the lexicographically smallest id. Neighbors, anchors and types come from the
TypedWalk class itself. Because each hop starts from the gold source, hop-2 rates are conditional on a correct
hop 1; they are not typed_walk's end-to-end accuracy.

- bridge hops (primary): hop 1 of two-hop, hops 1 and 2 of three-hop. These are the hops typed_walk walks.
- answer hop (supplementary): the last hop, whose target is the answer. typed_walk never walks it.
- top1 / top3: rank under typed_walk's rule. top1_strict: the partner's weight is strictly above all others.
  top1_tied: the partner has the maximum weight, possibly shared. A partner absent from the candidates is a miss.
- chance_top1 / chance_top3: expected rate of a uniform random order of the same candidates.
- distinct_hops: each (seed, source, relation, target) counted once, since questions share facts.
CIs are 95% percentile bootstraps over questions (hops of one question stay together).

Usage: uv run experiments/diag_top_neighbor.py [--no-log]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, code_hash, git_head, log_run  # noqa: E402
from src import common  # noqa: E402
from src.typed_walk import NEXT_TYPE, TypedWalk  # noqa: E402

RID = "20261226_diag_top_neighbor"
SEEDS = [13, 14, 15]
SPLITS = ["test", "dev"]
MH = ["multi_hop_2", "multi_hop_3"]
B, BOOT_SEED = 10000, 13
SAVED = {(13, "test"): "20261111_posthoc_test_typed_walk", (13, "dev"): "20261111_dev_typed_walk",
         **{(s, sp): f"20261111_rep_seed{s}_{sp}_typed_walk" for s in (14, 15) for sp in SPLITS}}


def hop_rows(tw, q, seed, split):
    steps, bridges = q["query"]["steps"], q["bridge_entities"]
    assert len(bridges) == len(steps) - 1 and len(q["answer_ids"]) == 1
    source, visited, rows = tw.anchor(q)[0], set(), []
    assert source is not None
    for i, ((rel, _), target) in enumerate(zip(steps, bridges + q["answer_ids"]), 1):
        visited.add(source)
        need = NEXT_TYPE[rel]
        assert tw.types.type[target] == need, (q["id"], rel, target)
        w = {n: x for n, x in tw.neighbors(source).items() if n not in visited and tw.types.type.get(n) == need}
        order = sorted(w, key=lambda n: (-w[n], n))
        gw, others = w.get(target), [x for n, x in w.items() if n != target]
        rows.append(dict(
            seed=seed, split=split, id=q["id"], type=q["type"], hop=i, role="bridge" if i < len(steps) else "answer",
            relation=rel, target_type=need, source=source[1] if isinstance(source, tuple) else source, target=target,
            n_candidates=len(order), rank=order.index(target) + 1 if gw is not None else None,
            target_weight=gw, top_neighbor=order[0] if order else None, top_weight=w[order[0]] if order else None,
            strict=gw is not None and all(gw > x for x in others),
            tied=gw is not None and all(gw >= x for x in others)))
        source = target
    return rows


def rate(rows, boot=False):
    n = len(rows)
    if not n:
        return dict(n_hops=0)
    hit = {k: [r["rank"] is not None and r["rank"] <= k for r in rows] for k in (1, 3)}
    out = dict(n_hops=n, n_questions=len({(r["seed"], r["split"], r["id"]) for r in rows}))
    for k in (1, 3):
        out[f"top{k}_count"], out[f"top{k}"] = sum(hit[k]), sum(hit[k]) / n
    out.update({f"top1_{x}_count": sum(r[x] for r in rows) for x in ("strict", "tied")})
    out["partner_not_a_neighbor_count"] = sum(r["rank"] is None for r in rows)
    out["mean_candidates"] = sum(r["n_candidates"] for r in rows) / n
    for k in (1, 3):
        out[f"chance_top{k}"] = sum(min(k, r["n_candidates"]) / r["n_candidates"]
                                    if r["rank"] is not None else 0 for r in rows) / n
    if boot:
        groups = {}
        for j, r in enumerate(rows):
            groups.setdefault((r["seed"], r["split"], r["id"]), []).append(j)
        size = np.array([len(g) for g in groups.values()])
        idx = np.random.default_rng(BOOT_SEED).integers(0, len(size), (B, len(size)))
        for k in (1, 3):
            s = np.array([sum(hit[k][j] for j in g) for g in groups.values()])
            out[f"top{k}_ci95"] = [float(x) for x in
                                   np.percentile(s[idx].sum(1) / size[idx].sum(1), [2.5, 97.5])]
    return out


def distinct(rows):
    return list({(r["seed"], r["source"], r["relation"], r["target"]): r for r in rows}.values())


def by(rows, field):
    return {v: rate([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}


def summary(rows):
    b, a = [r for r in rows if r["role"] == "bridge"], [r for r in rows if r["role"] == "answer"]
    m3 = [r for r in b if r["type"] == "multi_hop_3"]
    return dict(
        bridge_hops=dict(
            all=rate(b, True),
            two_hop_hop1=rate([r for r in b if r["type"] == "multi_hop_2"], True),
            three_hop_all=rate(m3, True),
            three_hop_hop1=rate([r for r in m3 if r["hop"] == 1], True),
            three_hop_hop2=rate([r for r in m3 if r["hop"] == 2], True),
            by_target_type=by(b, "target_type"), by_relation=by(b, "relation"), distinct_hops=rate(distinct(b))),
        answer_hop=dict(all=rate(a, True), **{t: rate([r for r in a if r["type"] == t], True) for t in MH},
                        by_relation=by(a, "relation")),
        bridge_and_answer_hops=rate(rows, True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true", help="do not append to RUN_LOG.md (repeat runs)")
    args = ap.parse_args()
    rows, checks = [], {}
    for seed in SEEDS:
        common.DATA = common.ROOT / "data" if seed == 13 else common.ROOT / "data" / "replicates" / f"seed{seed}"
        tw = TypedWalk(common.Corpus(), None)  # no scorer: only the graph walk is used
        for split in SPLITS:
            saved = {r["id"]: r for r in common.load_jsonl(
                RESULTS / SAVED[seed, split] / "per_question" / "typed_walk_k10.jsonl")}
            qs = [q for q in common.load_split(split) if q["type"] in MH]
            same_walk, n_ok, agree = 0, 0, 0
            for q in qs:
                hr = hop_rows(tw, q, seed, split)
                rows += hr
                same_walk += [h[0] for h in tw.walk(q)[1]] == saved[q["id"]]["bridges"]
                if saved[q["id"]]["path_exact"]:  # then bridge_exact must equal "every bridge hop is top-1"
                    n_ok += 1
                    agree += saved[q["id"]]["bridge_exact"] == all(
                        r["rank"] == 1 for r in hr if r["role"] == "bridge")
            assert same_walk == len(qs) and agree == n_ok, (seed, split, same_walk, agree, n_ok)
            checks[f"seed{seed}/{split}"] = dict(
                walk_reproduces_saved_bridges=f"{same_walk}/{len(qs)}",
                all_hops_top1_equals_saved_bridge_exact=f"{agree}/{n_ok} (questions with exact parsed path)")
    res = {}
    for split in SPLITS:
        sr = [r for r in rows if r["split"] == split]
        res[split] = dict(pooled=summary(sr), **{f"seed{s}": summary([r for r in sr if r["seed"] == s])
                                                 for s in SEEDS})
    out = dict(
        label="GOLD-LABEL DIAGNOSTIC: each hop starts from the gold source entity; not a method",
        config=dict(seeds=SEEDS, splits=SPLITS, bootstrap=B, bootstrap_seed=BOOT_SEED, git_head=git_head(),
                    code_hash=code_hash(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    definitions=__doc__),
        checks=checks, results=res, per_hop=rows)
    (RESULTS / f"{RID}.json").write_text(json.dumps(out, indent=1) + "\n")

    def f(m):
        return (f"top1 {m['top1_count']}/{m['n_hops']}={m['top1']:.3f}, top3 {m['top3_count']}/{m['n_hops']}="
                f"{m['top3']:.3f}, chance top1 {m['chance_top1']:.3f}")
    p = res["test"]["pooled"]
    head = "; ".join(f"{k}: {f(p['bridge_hops'][k])}" for k in
                     ("all", "two_hop_hop1", "three_hop_hop1", "three_hop_hop2"))
    head += f"; answer hop (not walked): {f(p['answer_hop']['all'])}"
    if not args.no_log:
        log_run(RID, "uv run experiments/diag_top_neighbor.py",
                "GOLD-LABEL DIAGNOSTIC, post hoc (camera-ready Review 1): rank of the true partner among type-matching "
                "co-mention neighbors of the gold source, typed_walk's rule; seeds 13-15, test and dev; output "
                f"`experiments/results/{RID}.json`; script not yet committed (sha256 in the JSON)",
                "test, pooled over seeds, bridge hops " + head)
    for split in SPLITS:
        for scope, s in res[split].items():
            print(f"\n== {split} {scope}")
            flat = {**{k: v for k, v in s["bridge_hops"].items() if not k.startswith("by_")},
                    **{f"type:{k}": v for k, v in s["bridge_hops"]["by_target_type"].items()},
                    **{f"rel:{k}": v for k, v in s["bridge_hops"]["by_relation"].items()},
                    **{f"ANSWER {k}": v for k, v in s["answer_hop"].items() if k != "by_relation"},
                    **{f"ANSWER rel:{k}": v for k, v in s["answer_hop"]["by_relation"].items()},
                    "bridge+answer": s["bridge_and_answer_hops"]}
            for k, m in flat.items():
                ci = " CI1 [{:.3f},{:.3f}] CI3 [{:.3f},{:.3f}]".format(*m["top1_ci95"], *m["top3_ci95"]) \
                    if "top1_ci95" in m else ""
                print(f"{k:28s} {f(m)}, chance top3 {m['chance_top3']:.3f}, strict {m['top1_strict_count']}, "
                      f"tied {m['top1_tied_count']}, absent {m['partner_not_a_neighbor_count']}, "
                      f"cands {m['mean_candidates']:.1f}{ci}")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
