# OrgKB structure pilot

Code, data, and saved results for the paper "When Does Structure Help? Bridge Resolution and Query Planning for Organizational GraphRAG" (Pradeep Singh, SCSN-AI 2027 workshop at IEEE ICSC 2027).

The pilot measures retrieval only. It uses no LLM, runs offline on a laptop CPU after the first model download, and uses only synthetic, template-generated text.

## Contents

| Path | What it is |
|---|---|
| `data/` | OrgKB corpus, directory, extracted graph, and OrgKB-QA questions (seed 13); see `data/DATASHEET.md` |
| `data/replicates/` | The same data for seeds 14 and 15 |
| `data/scripts/` | Generator scripts |
| `experiments/src/` | Retrieval systems, metrics, and diagnostics |
| `experiments/PLAN.md`, `PLAN_round2.md` | Hypotheses, protocol, and later additions |
| `experiments/RUN_LOG.md` | Log of the runs |
| `experiments/results/` | Saved outputs behind the paper's numbers |
| `paper/NUMBERS.md` | Source file for each number in the paper |
| `paper/tables/`, `paper/figures/` | Tables and figures |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Each script declares its own pinned dependencies. Run from this folder.

Regenerate the data:

```
uv run data/scripts/regenerate.py
uv run data/scripts/make_eval.py
for s in 14 15; do
  uv run data/scripts/regenerate.py --seed $s --out data/replicates/seed$s
  uv run data/scripts/make_eval.py --seed $s --data data/replicates/seed$s --out data/replicates/seed$s/eval
done
```

Run the experiments:

```
uv run experiments/run_all.py
uv run experiments/run_round2.py
uv run experiments/analysis_round2_post.py
for s in 14 15; do uv run experiments/run_replicates.py --seed $s; done
for s in 13 14 15; do uv run experiments/run_typed_walk.py --seed $s; done
uv run experiments/analysis_mh2_gap.py
uv run experiments/analysis_bridge_ranks.py
uv run experiments/analysis_rep_gaps.py
uv run experiments/analysis_typed_walk.py
uv run experiments/analysis_typed_walk_vs_ce.py
uv run experiments/diag_top_neighbor.py --no-log
uv run experiments/aggregate_seeds.py
```

Notes:

- New runs go to folders named with the current date, except `diag_top_neighbor.py`, which overwrites its saved JSON file. The follow-up and aggregation scripts read the saved `20261111_*` runs by name, so they reproduce the paper's numbers from those runs, not from your new ones.
- Running the scripts overwrites `experiments/configs/frozen.json` and files in `paper/tables/` and `paper/figures/`. Some captions and footnotes in the included tables were edited by hand, so use a copy if you want to keep them.
- Latency depends on the machine.

## Licenses

- Code: MIT, see `LICENSE`.
- Data: CC BY 4.0, see `LICENSE-DATA`.
