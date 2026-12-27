# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "rank-bm25==0.2.2"]
# ///
"""Rule-8 check on the replicates: dev/test gaps > 0.2 at k=10, with a per-template breakdown of each flagged slice.

Usage: uv run experiments/analysis_rep_gaps.py
"""
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import RESULTS, log_run, new_run_id  # noqa: E402
from src.common import ANSWERABLE, ROOT, load_jsonl  # noqa: E402

KINDS = ("main", "round2_systems")


def templates(seed, split):
    path = ROOT / "data" / "replicates" / f"seed{seed}" / "eval" / "splits" / f"{split}.jsonl"
    return {q["id"]: q["template"] for q in load_jsonl(path)}


def main():
    flags, breakdown = [], {}
    for seed in (14, 15):
        tpl = {s: templates(seed, s) for s in ("dev", "test")}
        for kind in KINDS:
            run = {s: RESULTS / f"20261111_rep_seed{seed}_{s}_{kind}" for s in ("dev", "test")}
            m = {s: json.loads((run[s] / "metrics.json").read_text()) for s in run}
            m = {s: v.get("systems", v) for s, v in m.items()}
            for system in m["dev"]:
                for t in ANSWERABLE:
                    gap = m["dev"][system]["k10"][t]["full_support"] - m["test"][system]["k10"][t]["full_support"]
                    if abs(gap) <= 0.2:
                        continue
                    flags.append(dict(seed=seed, system=system, type=t, dev_minus_test=gap))
                    for sysname in {system, "hybrid"}:
                        key = f"seed{seed}/{t}/{sysname}"
                        if key in breakdown:
                            continue
                        src = kind if sysname == system else "main"
                        by = defaultdict(lambda: dict(dev=[0, 0], test=[0, 0]))
                        for s in ("dev", "test"):
                            f = RESULTS / f"20261111_rep_seed{seed}_{s}_{src}" / "per_question" / f"{sysname}_k10.jsonl"
                            for r in load_jsonl(f):
                                if r["type"] == t:
                                    by[tpl[s][r["id"]]][s][0] += int(r["full_support"])
                                    by[tpl[s][r["id"]]][s][1] += 1
                        breakdown[key] = dict(sorted(by.items()))
    day = dt.date.today().strftime("%Y%m%d")
    rid = new_run_id(day, "rep_dev_test_gap_check")
    out = RESULTS / rid
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(threshold=0.2, k=10, seeds=[14, 15], kinds=KINDS), indent=1))
    (out / "metrics.json").write_text(json.dumps(dict(flags=flags, per_template=breakdown), indent=1))
    log_run(rid, "uv run experiments/analysis_rep_gaps.py",
            "rule-8 dev/test gap check on replicate runs (k=10), per-template [solved, n] for flagged slices",
            f"{len(flags)} flags: " + "; ".join(f"seed{f['seed']} {f['system']} {f['type']} {f['dev_minus_test']:+.3f}"
                                                 for f in flags))
    print(json.dumps(dict(flags=flags, per_template=breakdown), indent=1))


if __name__ == "__main__":
    main()
