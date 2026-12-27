# Run log

One entry per run. All runs are local CPU (Apple M3 Pro), cost 0 USD. Numbers below are copied by `run_all.py` from `experiments/results/<run_id>/metrics.json`.

## 20261111_dev_tune

- date: 2026-11-11T00:09:20
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): a29630f686b1
- command: `uv run experiments/run_all.py --stage dev`
- config: grid search on dev (k=10); frozen to experiments/configs/frozen.json
- cost: 0 USD (local, offline)
- headline: graph_local best {'min_weight': 8, 'max_neighbors': 5, 'ref_entities': False} FS@10=0.476; agentic_iter best {'read_m': 1, 'max_new': 1, 'merge_scheme': 'rrf', 'edge_filter': 1} FS@10=0.460; router mapping {'single_hop': 'hybrid', 'multi_hop': 'agentic_iter', 'aggregation': 'graph_local'}

## 20261111_dev_main

- date: 2026-11-11T00:09:28
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): a29630f686b1
- command: `uv run experiments/run_all.py --stage dev`
- config: frozen.json on dev, all systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.460 [0.381,0.556] docs=10.0; dense FS@10=0.317 [0.254,0.381] docs=10.0; hybrid FS@10=0.476 [0.397,0.556] docs=10.0; graph_local FS@10=0.476 [0.397,0.556] docs=73.4; agentic_iter FS@10=0.460 [0.365,0.556] docs=17.5; router FS@10=0.492 [0.413,0.571] docs=31.2; router_oracle FS@10=0.492 [0.413,0.571] docs=31.2

## 20261111_dev_tune_r2

- date: 2026-11-11T00:12:55
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): 0befd1535612
- command: `uv run experiments/run_all.py --stage dev`
- config: grid search on dev (k=10); frozen to experiments/configs/frozen.json
- cost: 0 USD (local, offline)
- headline: graph_local best {'min_weight': 8, 'max_neighbors': 5, 'ref_entities': False} FS@10=0.476; agentic_iter best {'read_m': 2, 'max_new': 3, 'merge_scheme': 'step1_first', 'edge_filter': None, 'sentence_focus': False} FS@10=0.508; router mapping {'single_hop': 'hybrid', 'multi_hop': 'agentic_iter', 'aggregation': 'agentic_iter'}

## 20261111_dev_tune_r3

- date: 2026-11-11T00:13:37
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): b88ed333c4c4
- command: `uv run experiments/run_all.py --stage dev`
- config: grid search on dev (k=10); frozen to experiments/configs/frozen.json
- cost: 0 USD (local, offline)
- headline: graph_local best {'min_weight': 8, 'max_neighbors': 5, 'ref_entities': False} FS@10=0.476; agentic_iter best {'read_m': 2, 'max_new': 3, 'merge_scheme': 'step1_first', 'edge_filter': None, 'sentence_focus': False} FS@10=0.508; router mapping {'single_hop': 'hybrid', 'multi_hop': 'agentic_iter', 'aggregation': 'agentic_iter'}

## 20261111_dev_main_r2

- date: 2026-11-11T00:13:45
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): b88ed333c4c4
- command: `uv run experiments/run_all.py --stage dev`
- config: frozen.json on dev, all systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.460 [0.381,0.556] docs=10.0; dense FS@10=0.317 [0.254,0.381] docs=10.0; hybrid FS@10=0.476 [0.397,0.556] docs=10.0; graph_local FS@10=0.476 [0.397,0.556] docs=73.4; agentic_iter FS@10=0.508 [0.413,0.603] docs=19.4; router FS@10=0.540 [0.444,0.635] docs=16.7; router_oracle FS@10=0.540 [0.444,0.635] docs=16.7

## 20261111_test_main

- date: 2026-11-11T00:14:16
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): b88ed333c4c4
- command: `uv run experiments/run_all.py --stage test`
- config: frozen.json on test (single frozen run), all systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.381 [0.327,0.435] docs=10.0; dense FS@10=0.299 [0.252,0.347] docs=10.0; hybrid FS@10=0.374 [0.326,0.422] docs=10.0; graph_local FS@10=0.395 [0.340,0.442] docs=69.1; agentic_iter FS@10=0.354 [0.306,0.401] docs=19.0; router FS@10=0.367 [0.320,0.415] docs=15.9; router_oracle FS@10=0.361 [0.313,0.408] docs=16.5; router classifier acc=0.918

## 20261111_test_ablation_edges

- date: 2026-11-11T00:14:22
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): b88ed333c4c4
- command: `uv run experiments/run_all.py --stage test`
- config: frozen.json on test, graph_local min_weight and agentic_iter edge_filter set to 1 and 3
- cost: 0 USD (local, offline)
- headline: graph_local_w1 FS@10=0.388 [0.333,0.435] docs=118.9; agentic_iter_w1 FS@10=0.354 [0.306,0.401] docs=19.0; graph_local_w3 FS@10=0.388 [0.333,0.435] docs=118.9; agentic_iter_w3 FS@10=0.354 [0.306,0.401] docs=19.1

## 20261111_dev_diag_oracle_bridge

- date: 2026-11-11T00:15:33
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): 81a06dcf1e41
- command: `uv run experiments/run_all.py --stage diag`
- config: DIAGNOSTIC (uses gold bridge_entities; not a system) on dev, k in {10,20}
- cost: 0 USD (local, offline)
- headline: k10 single_hop=1.000 multi_hop_2=0.889 multi_hop_3=0.333 aggregation=0.333 overall=0.683; k20 single_hop=1.000 multi_hop_2=0.944 multi_hop_3=0.750 aggregation=0.533 overall=0.825

## 20261111_test_diag_oracle_bridge

- date: 2026-11-11T00:15:36
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): 81a06dcf1e41
- command: `uv run experiments/run_all.py --stage diag`
- config: DIAGNOSTIC (uses gold bridge_entities; not a system) on test, k in {10,20}
- cost: 0 USD (local, offline)
- headline: k10 single_hop=0.929 multi_hop_2=0.429 multi_hop_3=0.250 aggregation=0.400 overall=0.531; k20 single_hop=0.929 multi_hop_2=0.857 multi_hop_3=0.393 aggregation=0.543 overall=0.714

## 20261111_test_main (post-hoc)

- date: 2026-11-11T00:15:36
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): 81a06dcf1e41
- command: `uv run experiments/run_all.py --stage diag`
- config: paired bootstrap at k=5,20 from 20261111_test_main/per_question
- cost: 0 USD (local, offline)
- headline: agentic_iter-bm25 k20 MH2 diff=+0.095 [-0.048,+0.262]; agentic_iter-hybrid k20 MH2 diff=+0.167 [+0.048,+0.286]

## 20261111_test_ablation_edges_r2

- date: 2026-11-11T00:17:23
- git HEAD: 326ae23-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): 0ad35da27cf1
- command: `uv run experiments/run_all.py --stage ablation`
- config: frozen.json on test; graph_local min_weight 1 vs 3 (frozen 5-neighbor cap, and no cap: allnb), agentic_iter edge_filter 1 vs 3
- cost: 0 USD (local, offline)
- headline: graph_local_w1 FS@10=0.388 [0.333,0.435] docs=118.9; graph_local_allnb_w1 FS@10=0.381 [0.333,0.429] docs=320.1; agentic_iter_w1 FS@10=0.354 [0.306,0.401] docs=19.0; graph_local_w3 FS@10=0.388 [0.333,0.435] docs=118.9; graph_local_allnb_w3 FS@10=0.381 [0.333,0.429] docs=294.5; agentic_iter_w3 FS@10=0.354 [0.306,0.401] docs=19.1

## Notes (written by the experiment runner, no new numbers)

- **Superseded development runs (dev only):** `20261111_dev_tune` and `20261111_dev_main` used agentic_iter
  entity selection in alphabetical id order (the order stored in `mentions.jsonl`). It was replaced by mention
  count x IDF salience plus an optional sentence-focus rule before `20261111_dev_tune_r2`. `20261111_dev_tune_r2`
  then crashed in its dev_main step (a router bookkeeping bug, fixed); the empty result directory was removed.
  `20261111_dev_tune_r3` produced `experiments/configs/frozen.json`.
- **Frozen test runs:** `20261111_test_main` is the single frozen test run of all systems. `20261111_test_ablation_edges`
  is superseded by `20261111_test_ablation_edges_r2`. Its rows are a strict subset of r2, and r2 adds graph_local
  without the neighbor cap. Neither ablation changes the frozen configuration.
- **Diagnostics:** `*_diag_oracle_bridge` runs use gold `bridge_entities` from the question files. They are
  analyses, not systems, and must not be reported as a retrieval method.
- **Code changes after the frozen test run** (they explain the different code hashes): the diagnostics module and
  the post-hoc paired bootstrap; the extra ablation variant; table and figure formatting; and the
  `requires-python` pin set to `>=3.12,<3.13` to create `run_all.py.lock`. None of them changes a system.
- **Reproduction check:** `uv run experiments/run_all.py` was run in a clean scratch copy of the repository
  (no results, configs, or log). Every metrics.json and `frozen.json` matched these runs, except for wall-clock
  latency fields, which vary by about 20-30% between runs.

## 20261111_analysis_mh2_breakdown

- date: 2026-11-11T00:24:32
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: SUPPLEMENTARY: per-template breakdown read from 20261111_dev_main_r2 and 20261111_test_main (no retrieval)
- cost: 0 USD (local, offline)
- headline: MH2 shared templates bm25: dev 6/18 vs test 5/34 (Fisher p=0.1148); MH2 shared templates hybrid: dev 6/18 vs test 3/34 (Fisher p=0.0355); MH2 shared templates agentic_iter: dev 9/18 vs test 2/34 (Fisher p=0.0005)

## 20261111_dev_control_agentic_default

- date: 2026-11-11T00:24:34
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: CONTROL: agentic_iter untuned defaults {'read_m': 2, 'max_new': 3, 'merge_scheme': 'rrf', 'edge_filter': None, 'sentence_focus': False} on dev, k=10
- cost: 0 USD (local, offline)
- headline: single_hop=0.889 multi_hop_2=0.444 multi_hop_3=0.000 aggregation=0.333 overall=0.460

## 20261111_test_control_agentic_default

- date: 2026-11-11T00:24:37
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: CONTROL: agentic_iter untuned defaults {'read_m': 2, 'max_new': 3, 'merge_scheme': 'rrf', 'edge_filter': None, 'sentence_focus': False} on test, k=10
- cost: 0 USD (local, offline)
- headline: single_hop=0.905 multi_hop_2=0.048 multi_hop_3=0.000 aggregation=0.343 overall=0.354

## 20261111_supp_cv5_agentic

- date: 2026-11-11T00:25:41
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: SUPPLEMENTARY ROBUSTNESS ANALYSIS (not the frozen test result): 5-fold CV over dev+test, agentic_iter grid of 288 configs, k=10
- cost: 0 USD (local, offline)
- headline: MH2 agentic_tuned mean=0.267 sd=0.160; MH2 agentic_default mean=0.167 sd=0.167; MH2 hybrid mean=0.150 sd=0.109; MH2 bm25 mean=0.183 sd=0.109; overall agentic_tuned mean=0.429, hybrid mean=0.405

## 20261111_analysis_mh2_breakdown_r2

- date: 2026-11-11T00:26:37
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: SUPPLEMENTARY: per-template breakdown read from 20261111_dev_main_r2 and 20261111_test_main (no retrieval)
- cost: 0 USD (local, offline)
- headline: MH2 shared templates bm25: dev 6/18 vs test 5/34 (Fisher p=0.1148); MH2 shared templates hybrid: dev 6/18 vs test 3/34 (Fisher p=0.0355); MH2 shared templates agentic_iter: dev 9/18 vs test 2/34 (Fisher p=0.0005)

## 20261111_dev_control_agentic_default_r2

- date: 2026-11-11T00:26:38
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: CONTROL: agentic_iter untuned defaults {'read_m': 2, 'max_new': 3, 'merge_scheme': 'rrf', 'edge_filter': None, 'sentence_focus': False} on dev, k=10
- cost: 0 USD (local, offline)
- headline: single_hop=0.889 multi_hop_2=0.444 multi_hop_3=0.000 aggregation=0.333 overall=0.460

## 20261111_test_control_agentic_default_r2

- date: 2026-11-11T00:26:41
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: CONTROL: agentic_iter untuned defaults {'read_m': 2, 'max_new': 3, 'merge_scheme': 'rrf', 'edge_filter': None, 'sentence_focus': False} on test, k=10
- cost: 0 USD (local, offline)
- headline: single_hop=0.905 multi_hop_2=0.048 multi_hop_3=0.000 aggregation=0.343 overall=0.354

## 20261111_supp_cv5_agentic_r2

- date: 2026-11-11T00:27:46
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_mh2_gap.py`
- config: SUPPLEMENTARY ROBUSTNESS ANALYSIS (not the frozen test result): 5-fold CV over dev+test, agentic_iter grid of 288 configs, k=10
- cost: 0 USD (local, offline)
- headline: MH2 agentic_tuned mean=0.267 sd=0.160; MH2 agentic_default mean=0.167 sd=0.167; MH2 hybrid mean=0.150 sd=0.109; MH2 bm25 mean=0.183 sd=0.109; overall agentic_tuned mean=0.429, hybrid mean=0.405; MH2 out-of-fold dev-origin/test-origin: agentic_cv_tuned 8/18 vs 8/42, agentic_frozen_dev_tuned 9/18 vs 2/42, bm25 6/18 vs 5/42, hybrid 6/18 vs 3/42, agentic_default 8/18 vs 2/42

## 20261111_analysis_mh2_bridge_ranks

- date: 2026-11-11T00:28:59
- git HEAD: 7fe9c61; code hash (sha256 of experiments/src/*.py + run_all.py): 23d9a7865b96
- command: `uv run experiments/analysis_bridge_ranks.py`
- config: SUPPLEMENTARY mechanism analysis, frozen agentic_iter on MH2 dev+test (uses gold bridges for analysis)
- cost: 0 USD (local, offline)
- headline: dev: bridge found at step 1 10/18, full support given found 7/10, median hop-2 rank 4 (step-2 query) vs 4 (bridge-only query); test: bridge found at step 1 16/42, full support given found 2/16, median hop-2 rank 12 (step-2 query) vs 8 (bridge-only query)

## Notes on the MH2 dev/test gap investigation (no new numbers; see the runs above)

- The frozen test result (`20261111_test_main`) is unchanged. No code bug was found, so the frozen configuration
  was not re-run and no table or figure was regenerated.
- The `*_r2` runs of `analysis_mh2_breakdown`, `dev_control_agentic_default`, and `test_control_agentic_default`
  are deterministic re-runs with identical metrics (the script was re-run to extend the CV output).
  `20261111_supp_cv5_agentic_r2` supersedes `20261111_supp_cv5_agentic`: its per-fold numbers are the same, and it
  adds the dev-origin vs test-origin breakdown and per-question held-out outputs.
- `20261111_supp_cv5_agentic_r2` is a SUPPLEMENTARY ROBUSTNESS ANALYSIS. Its folds mix dev and test questions,
  so it must not be presented as a held-out test result.

## 20261111_posthoc_typed_graph_oracle

- date: 2026-11-11T01:03:04
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: ORACLE DIAGNOSTIC, POST-HOC: gold typed graph + regex path parse; corruption p in {1.0,0.9,0.7,0.5} and 30% edge drop; 5 draws; dev+test multi-hop
- cost: 0 USD (local, offline)
- headline: parse exact dev 30/30, test 69/70; hybrid/parsed devtest MH2 k10 p1.0=0.533, p0.9=0.507, p0.7=0.387, p0.5=0.307, drop0.3=0.393; MH3 k10 p1.0=0.275, p0.9=0.240, p0.7=0.170, p0.5=0.105, drop0.3=0.170; sanity {'k10': '100/100 questions retrieve the same docs as oracle-bridge (interleave)', 'k20': '100/100 questions retrieve the same docs as oracle-bridge (interleave)'}

## 20261111_dev_graph_local_nocap

- date: 2026-11-11T01:03:06
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: graph_local, no neighbor cap, min_weight 1/3/8, dev
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.476 docs=328 edge precision=0.085; w3: FS@10=0.476 docs=302 edge precision=0.169; w8: FS@10=0.476 docs=73 edge precision=0.765

## 20261111_posthoc_test_graph_local_nocap

- date: 2026-11-11T01:03:11
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: POST-HOC graph_local, no neighbor cap, min_weight 1/3/8, test
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.381 docs=320 edge precision=0.083; w3: FS@10=0.381 docs=295 edge precision=0.160; w8: FS@10=0.395 docs=70 edge precision=0.689

## 20261111_dev_round2_systems

- date: 2026-11-11T01:04:25
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: round-2 systems on dev, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.492 [0.413,0.587] MH2=0.278 docs=50; dense_bge FS@10=0.333 [0.254,0.413] MH2=0.167 docs=10; ppr FS@10=0.397 [0.286,0.508] MH2=0.389 docs=476; graph_local_bm25 FS@10=0.492 [0.412,0.587] MH2=0.389 docs=73; agentic_iter_bm25 FS@10=0.444 [0.365,0.540] MH2=0.333 docs=22

## 20261111_posthoc_test_round2_systems

- date: 2026-11-11T01:07:06
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: POST-HOC round-2 systems on test, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.435 [0.388,0.490] MH2=0.095 docs=50; dense_bge FS@10=0.361 [0.313,0.415] MH2=0.048 docs=10; ppr FS@10=0.265 [0.204,0.320] MH2=0.119 docs=476; graph_local_bm25 FS@10=0.415 [0.361,0.470] MH2=0.143 docs=69; agentic_iter_bm25 FS@10=0.367 [0.313,0.422] MH2=0.167 docs=21

## 20261111_posthoc_routing_ceilings

- date: 2026-11-11T01:07:07
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: ORACLE DIAGNOSTIC, POST-HOC: routing ceilings from saved per-question outputs (test)
- cost: 0 USD (local, offline)
- headline: round1/k10: per-type best=0.408 (docs 30.3), any-system=0.435; round1+round2/k10: per-type best=0.456 (docs 34.2), any-system=0.503; round1/k20: per-type best=0.497 (docs 39.1), any-system=0.537; round1+round2/k20: per-type best=0.517 (docs 41.0), any-system=0.585

## 20261111_dev_oracle_bridge_merges

- date: 2026-11-11T01:07:10
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: ORACLE DIAGNOSTIC: oracle-bridge with step1_first / rrf / interleave merges, dev, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.889 k20=0.944 MH3 k10=0.333 k20=0.750; rrf MH2 k10=0.833 k20=0.944 MH3 k10=0.167 k20=0.333; interleave MH2 k10=0.833 k20=0.944 MH3 k10=0.333 k20=0.750

## 20261111_posthoc_test_oracle_bridge_merges

- date: 2026-11-11T01:07:19
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/run_round2.py`
- config: ORACLE DIAGNOSTIC, POST-HOC: oracle-bridge with step1_first / rrf / interleave merges, test, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.429 k20=0.857 MH3 k10=0.250 k20=0.393; rrf MH2 k10=0.429 k20=0.714 MH3 k10=0.250 k20=0.321; interleave MH2 k10=0.405 k20=0.690 MH3 k10=0.250 k20=0.393

## 20261111_posthoc_round2_postprocessing

- date: 2026-11-11T01:08:45
- git HEAD: 0d621b1-dirty; code hash (sha256 of experiments/src/*.py + run_all.py): e7301ef7f0c5
- command: `uv run experiments/analysis_round2_post.py`
- config: POST-HOC: rule-8 per-template gap check and paired bootstrap of round-2 systems vs frozen hybrid/BM25 (test)
- cost: 0 USD (local, offline)
- headline: ce_rerank-hybrid overall k10 +0.061 [+0.020,+0.102]; dense_bge-hybrid overall k10 -0.014 [-0.048,+0.020]; ppr-hybrid overall k10 -0.109 [-0.184,-0.041]; graph_local_bm25-hybrid overall k10 +0.041 [-0.007,+0.088]; agentic_iter_bm25-hybrid overall k10 -0.007 [-0.054,+0.048]; gaps: dense_bge/aggregation on dev templates only: {'dev/dense_bge': [2, 15], 'dev/hybrid': [6, 15], 'test/dense_bge': [7, 26], 'test/hybrid': [7, 26]}; ppr/multi_hop_2 on dev templates only: {'dev/ppr': [7, 18], 'dev/hybrid': [6, 18], 'test/ppr': [5, 34], 'test/hybrid': [3, 34]}; graph_local_bm25/multi_hop_2 on dev templates only: {'dev/graph_local_bm25': [7, 18], 'dev/hybrid': [6, 18], 'test/graph_local_bm25': [6, 34], 'test/hybrid': [3, 34]}

## Notes on round 2 (no new numbers; see the runs above and experiments/PLAN_round2.md)

- All seed-13 test-split runs from this round carry `posthoc` in their run ID. The frozen runs
  (`20261111_test_main`, `20261111_test_ablation_edges*`) and `paper/tables/main_results.tex` are unchanged.
  `paper/tables/k_sweep.tex` was regenerated: the frozen block is identical, and post-hoc and oracle blocks
  were added.
- ORACLE DIAGNOSTICS (upper bounds, not methods): `*_posthoc_typed_graph_oracle` (gold typed graph from
  world.json), `*_oracle_bridge_merges` (gold bridge entities), and `*_posthoc_routing_ceilings` (selection by
  gold type / per-question outcome on test).
- The typed-graph path parser (`experiments/src/typed_oracle.py`) was developed on dev multi-hop questions only.
  Three rule fixes were made on dev: keep skipped cues for later states, drop cues that name the current
  node's type, and allow a type noun between the anchor and an adjacent cue. The parser was then frozen and
  run once on test. Its dev parse accuracy is optimistic by construction.
- Sanity check recorded in the typed-graph run: with the gold path and an uncorrupted graph, the typed-graph
  retriever returns exactly the same documents as oracle-bridge with interleave merging on all 100 questions.
- Rule-8 dev/test gaps above 0.2 (`*_posthoc_round2_postprocessing`): ppr and graph_local_bm25 on two-hop
  match frozen hybrid's own gap on the same slice (split composition). dense_bge on aggregation (dev lower) is
  driven by test-only templates and by dense retrieval missing incident-anchored dev templates. No code bug
  was found.

## 20261111_rep_seed14_dev_main

- date: 2026-11-11T01:21:03
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 frozen.json (seed 13, no re-tuning) on dev, all round-1 systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.349 [0.270,0.429] docs=10.0; dense FS@10=0.286 [0.206,0.365] docs=10.0; hybrid FS@10=0.317 [0.238,0.413] docs=10.0; graph_local FS@10=0.365 [0.286,0.444] docs=86.9; agentic_iter FS@10=0.317 [0.238,0.413] docs=19.7; router FS@10=0.333 [0.238,0.429] docs=16.3; router_oracle FS@10=0.317 [0.238,0.413] docs=16.7; router classifier acc=0.921

## 20261111_rep_seed15_dev_main

- date: 2026-11-11T01:21:04
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 frozen.json (seed 13, no re-tuning) on dev, all round-1 systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.413 [0.333,0.492] docs=10.0; dense FS@10=0.444 [0.333,0.556] docs=10.0; hybrid FS@10=0.492 [0.397,0.587] docs=10.0; graph_local FS@10=0.508 [0.428,0.603] docs=79.2; agentic_iter FS@10=0.476 [0.381,0.571] docs=19.7; router FS@10=0.492 [0.397,0.587] docs=16.3; router_oracle FS@10=0.476 [0.381,0.571] docs=17.0; router classifier acc=0.937

## 20261111_rep_seed14_test_main

- date: 2026-11-11T01:21:37
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 frozen.json (seed 13, no re-tuning) on test, all round-1 systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.381 [0.333,0.435] docs=10.0; dense FS@10=0.320 [0.272,0.374] docs=10.0; hybrid FS@10=0.388 [0.347,0.435] docs=10.0; graph_local FS@10=0.401 [0.361,0.449] docs=72.0; agentic_iter FS@10=0.361 [0.313,0.415] docs=19.8; router FS@10=0.367 [0.320,0.415] docs=16.7; router_oracle FS@10=0.367 [0.320,0.415] docs=17.1; router classifier acc=0.939

## 20261111_rep_seed15_test_main

- date: 2026-11-11T01:21:37
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 frozen.json (seed 13, no re-tuning) on test, all round-1 systems, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: bm25 FS@10=0.361 [0.313,0.408] docs=10.0; dense FS@10=0.306 [0.259,0.354] docs=10.0; hybrid FS@10=0.361 [0.306,0.415] docs=10.0; graph_local FS@10=0.381 [0.333,0.435] docs=88.1; agentic_iter FS@10=0.354 [0.306,0.408] docs=20.0; router FS@10=0.354 [0.299,0.408] docs=17.0; router_oracle FS@10=0.354 [0.299,0.408] docs=17.4; router classifier acc=0.925

## 20261111_rep_seed14_dev_round2_systems

- date: 2026-11-11T01:23:40
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 round-2 systems on dev, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.365 [0.286,0.444] MH2=0.111 docs=50; dense_bge FS@10=0.302 [0.238,0.365] MH2=0.000 docs=10; ppr FS@10=0.206 [0.127,0.302] MH2=0.111 docs=487; graph_local_bm25 FS@10=0.333 [0.254,0.413] MH2=0.056 docs=87; agentic_iter_bm25 FS@10=0.333 [0.254,0.429] MH2=0.111 docs=23

## 20261111_rep_seed15_dev_round2_systems

- date: 2026-11-11T01:23:41
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 round-2 systems on dev, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.492 [0.413,0.572] MH2=0.222 docs=50; dense_bge FS@10=0.460 [0.381,0.540] MH2=0.222 docs=10; ppr FS@10=0.302 [0.206,0.397] MH2=0.167 docs=498; graph_local_bm25 FS@10=0.429 [0.349,0.508] MH2=0.111 docs=79; agentic_iter_bm25 FS@10=0.381 [0.302,0.460] MH2=0.111 docs=22

## 20261111_rep_seed14_test_round2_systems

- date: 2026-11-11T01:28:05
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 round-2 systems on test, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.422 [0.367,0.470] MH2=0.119 docs=50; dense_bge FS@10=0.347 [0.299,0.395] MH2=0.048 docs=10; ppr FS@10=0.286 [0.224,0.347] MH2=0.190 docs=487; graph_local_bm25 FS@10=0.388 [0.340,0.435] MH2=0.095 docs=72; agentic_iter_bm25 FS@10=0.367 [0.320,0.422] MH2=0.119 docs=21

## 20261111_rep_seed14_dev_graph_local_nocap

- date: 2026-11-11T01:28:08
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 graph_local, no neighbor cap, min_weight 1/3/8, dev
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.317 docs=395 edge precision=0.099; w3: FS@10=0.317 docs=359 edge precision=0.191; w8: FS@10=0.365 docs=91 edge precision=0.786

## 20261111_rep_seed15_test_round2_systems

- date: 2026-11-11T01:28:10
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 round-2 systems on test, k in {5,10,20}
- cost: 0 USD (local, offline)
- headline: ce_rerank FS@10=0.422 [0.367,0.476] MH2=0.214 docs=50; dense_bge FS@10=0.374 [0.320,0.435] MH2=0.190 docs=10; ppr FS@10=0.265 [0.211,0.327] MH2=0.238 docs=498; graph_local_bm25 FS@10=0.381 [0.333,0.429] MH2=0.214 docs=88; agentic_iter_bm25 FS@10=0.354 [0.299,0.408] MH2=0.238 docs=22

## 20261111_rep_seed15_dev_graph_local_nocap

- date: 2026-11-11T01:28:12
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 graph_local, no neighbor cap, min_weight 1/3/8, dev
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.492 docs=343 edge precision=0.088; w3: FS@10=0.492 docs=319 edge precision=0.170; w8: FS@10=0.508 docs=81 edge precision=0.731

## 20261111_rep_seed14_test_graph_local_nocap

- date: 2026-11-11T01:28:14
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: HELD-OUT REPLICATION seed 14 graph_local, no neighbor cap, min_weight 1/3/8, test
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.401 docs=311 edge precision=0.083; w3: FS@10=0.401 docs=289 edge precision=0.149; w8: FS@10=0.401 docs=75 edge precision=0.744

## 20261111_rep_seed15_test_graph_local_nocap

- date: 2026-11-11T01:28:19
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: HELD-OUT REPLICATION seed 15 graph_local, no neighbor cap, min_weight 1/3/8, test
- cost: 0 USD (local, offline)
- headline: w1: FS@10=0.381 docs=338 edge precision=0.086; w3: FS@10=0.381 docs=321 edge precision=0.156; w8: FS@10=0.381 docs=92 edge precision=0.729

## 20261111_rep_seed14_typed_graph_oracle

- date: 2026-11-11T01:28:20
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 14: gold typed graph + regex path parse; conditions ['p1.0', 'p0.7', 'p0.5']; 5 draws; dev+test multi-hop
- cost: 0 USD (local, offline)
- headline: parse exact dev 29/30, test 69/70; hybrid/parsed devtest MH2 k10 p1.0=0.467, p0.7=0.353, p0.5=0.280; MH3 k10 p1.0=0.200, p0.7=0.105, p0.5=0.065; sanity {'k10': '100/100 questions retrieve the same docs as oracle-bridge (interleave)', 'k20': '100/100 questions retrieve the same docs as oracle-bridge (interleave)'}

## 20261111_rep_seed14_dev_oracle_bridge_merges

- date: 2026-11-11T01:28:24
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 14 oracle-bridge with step1_first / rrf / interleave merges, dev, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.444 k20=0.667 MH3 k10=0.167 k20=0.583; rrf MH2 k10=0.444 k20=0.611 MH3 k10=0.167 k20=0.333; interleave MH2 k10=0.444 k20=0.611 MH3 k10=0.167 k20=0.417

## 20261111_rep_seed15_typed_graph_oracle

- date: 2026-11-11T01:28:25
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 15: gold typed graph + regex path parse; conditions ['p1.0', 'p0.7', 'p0.5']; 5 draws; dev+test multi-hop
- cost: 0 USD (local, offline)
- headline: parse exact dev 30/30, test 67/70; hybrid/parsed devtest MH2 k10 p1.0=0.583, p0.7=0.460, p0.5=0.377; MH3 k10 p1.0=0.175, p0.7=0.120, p0.5=0.080; sanity {'k10': '100/100 questions retrieve the same docs as oracle-bridge (interleave)', 'k20': '100/100 questions retrieve the same docs as oracle-bridge (interleave)'}

## 20261111_rep_seed15_dev_oracle_bridge_merges

- date: 2026-11-11T01:28:30
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 15 oracle-bridge with step1_first / rrf / interleave merges, dev, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.611 k20=0.722 MH3 k10=0.167 k20=0.417; rrf MH2 k10=0.500 k20=0.722 MH3 k10=0.083 k20=0.333; interleave MH2 k10=0.500 k20=0.722 MH3 k10=0.167 k20=0.417

## 20261111_rep_seed14_test_oracle_bridge_merges

- date: 2026-11-11T01:28:35
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 14`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 14 oracle-bridge with step1_first / rrf / interleave merges, test, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.619 k20=0.881 MH3 k10=0.214 k20=0.536; rrf MH2 k10=0.429 k20=0.810 MH3 k10=0.214 k20=0.357; interleave MH2 k10=0.476 k20=0.833 MH3 k10=0.250 k20=0.464

## 20261111_rep_seed15_test_oracle_bridge_merges

- date: 2026-11-11T01:28:39
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/run_replicates.py --seed 15`
- config: ORACLE DIAGNOSTIC, HELD-OUT REPLICATION seed 15 oracle-bridge with step1_first / rrf / interleave merges, test, k in {10,20}
- cost: 0 USD (local, offline)
- headline: step1_first MH2 k10=0.762 k20=0.881 MH3 k10=0.286 k20=0.607; rrf MH2 k10=0.595 k20=0.881 MH3 k10=0.214 k20=0.464; interleave MH2 k10=0.619 k20=0.857 MH3 k10=0.250 k20=0.536

## 20261111_rep_cross_seed_aggregate

- date: 2026-11-11T01:28:48
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/aggregate_seeds.py`
- config: cross-seed aggregate of saved test outputs (seeds 13-15, k=10) and pre-registered claim checks; typed-graph row is an ORACLE DIAGNOSTIC
- cost: 0 USD (local, offline)
- headline: bm25 overall 0.37 (0.36--0.38) MH2 0.13 (0.10--0.17); hybrid overall 0.37 (0.36--0.39) MH2 0.10 (0.05--0.19); ce_rerank overall 0.43 (0.42--0.44) MH2 0.14 (0.10--0.21); graph_local overall 0.39 (0.38--0.40) MH2 0.12 (0.07--0.21); agentic_iter_bm25 overall 0.36 (0.35--0.37) MH2 0.17 (0.12--0.24); router overall 0.36 (0.35--0.37) MH2 0.13 (0.05--0.21); ppr overall 0.27 (0.27--0.29) MH2 0.18 (0.12--0.24); typed oracle p=1.0 MH2 0.50 (0.40--0.62); claims: H1=held, H2=held, H3=held, flat_competitive_single_hop=held, ce_best_overall_via_aggregation=FAILED, no_real_system_solves_three_hop=held, typed_graph_declines_with_precision=FAILED, comention_precision_cost_not_support=held

## 20261111_rep_dev_test_gap_check

- date: 2026-11-11T01:29:30
- git HEAD: 37b9709; code hash (sha256 of experiments/src/*.py + run_all.py): 662d26e1ec5a
- command: `uv run experiments/analysis_rep_gaps.py`
- config: rule-8 dev/test gap check on replicate runs (k=10), per-template [solved, n] for flagged slices
- cost: 0 USD (local, offline)
- headline: 11 flags: seed15 bm25 aggregation +0.324; seed15 dense aggregation +0.352; seed15 hybrid aggregation +0.362; seed15 graph_local aggregation +0.362; seed15 agentic_iter aggregation +0.381; seed15 router aggregation +0.448; seed15 router_oracle aggregation +0.381; seed15 ce_rerank aggregation +0.257; seed15 dense_bge aggregation +0.210; seed15 graph_local_bm25 aggregation +0.390; seed15 agentic_iter_bm25 aggregation +0.248

## Notes on the held-out replication (no new numbers; see the rep_* runs above)

- Seeds 14 and 15 (`data/replicates/seed{14,15}`, generated after the seed-13 freeze) were run with
  `configs/frozen.json` and the round-2 settings unchanged: no re-tuning, same router mapping. Their test runs are
  genuine held-out replications. In `*_rep_cross_seed_aggregate`, seed 13 contributes its frozen test runs for
  round-1 systems and its POST-HOC test runs for round-2 systems, the typed-graph oracle, and the uncapped ablation.
- ORACLE DIAGNOSTICS (upper bounds): `*_rep_seed*_typed_graph_oracle` (gold typed graph, p in {1.0, 0.7, 0.5}),
  `*_rep_seed*_{dev,test}_oracle_bridge_merges` (gold bridges), and router_oracle. The typed-graph path parser was
  frozen on seed-13 dev and not changed for the replicates (test parse exact: seed 14 69/70, seed 15 67/70).
- The claim checks were pre-registered in PLAN.md before any replicate run. Two failed:
  - "Cross-encoder best overall via aggregation" fails on seed 14. It is still the best real system overall and
    its largest gain is still on aggregation, but the gain over hybrid (+0.086 on aggregation) has a CI that
    includes 0.
  - "Typed-graph curve declines with precision" fails on seed 15 only by the pre-registered magnitude threshold:
    three-hop at k=10 drops 0.175 to 0.080 (0.095 < 0.10). The curve is strictly monotone in every cell on all seeds.
- Rule 8 (`*_rep_dev_test_gap_check`): seed-15 aggregation has dev minus test above 0.2 for every system,
  including hybrid (+0.36). Per-template breakdown: dev has 3 ag_skill_people questions (all solved, none in test),
  and test has 10 questions from templates absent from dev. This is split composition with 15 dev questions, not a bug.
- The two replicate runs ran concurrently on the same machine, so their latency figures are inflated and not
  comparable with seed 13.

## 20261111_dev_typed_walk

- date: 2026-11-11T01:51:54
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 13`
- config: seed 13 dev (not used for tuning); typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.571 MH2=0.611 MH3=0.083 bridge_exact MH2=0.667 MH3=0.500; typed_walk k20: all=0.714 MH2=0.778 MH3=0.333 bridge_exact MH2=0.667 MH3=0.500; typed_walk_top2 k10: all=0.556 MH2=0.500 MH3=0.167 bridge_exact MH2=0.667 MH3=0.250; typed_walk_top2 k20: all=0.667 MH2=0.722 MH3=0.167 bridge_exact MH2=0.667 MH3=0.250

## 20261111_posthoc_test_typed_walk

- date: 2026-11-11T01:51:59
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 13`
- config: POST-HOC (seed 13 test); typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.456 MH2=0.310 MH3=0.071 bridge_exact MH2=0.595 MH3=0.393; typed_walk k20: all=0.551 MH2=0.500 MH3=0.143 bridge_exact MH2=0.595 MH3=0.393; typed_walk_top2 k10: all=0.415 MH2=0.190 MH3=0.036 bridge_exact MH2=0.595 MH3=0.357; typed_walk_top2 k20: all=0.537 MH2=0.476 MH3=0.107 bridge_exact MH2=0.595 MH3=0.357

## 20261111_rep_seed14_dev_typed_walk

- date: 2026-11-11T01:52:16
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 14`
- config: seed 14 dev: designed after seed-13 results, untuned; typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.413 MH2=0.333 MH3=0.167 bridge_exact MH2=0.667 MH3=0.500; typed_walk k20: all=0.492 MH2=0.389 MH3=0.250 bridge_exact MH2=0.667 MH3=0.500; typed_walk_top2 k10: all=0.365 MH2=0.167 MH3=0.167 bridge_exact MH2=0.667 MH3=0.417; typed_walk_top2 k20: all=0.492 MH2=0.389 MH3=0.250 bridge_exact MH2=0.667 MH3=0.417

## 20261111_rep_seed14_test_typed_walk

- date: 2026-11-11T01:52:21
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 14`
- config: seed 14 test: designed after seed-13 results, untuned; typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.476 MH2=0.286 MH3=0.107 bridge_exact MH2=0.619 MH3=0.429; typed_walk k20: all=0.585 MH2=0.571 MH3=0.179 bridge_exact MH2=0.619 MH3=0.429; typed_walk_top2 k10: all=0.449 MH2=0.262 MH3=0.000 bridge_exact MH2=0.619 MH3=0.143; typed_walk_top2 k20: all=0.585 MH2=0.571 MH3=0.179 bridge_exact MH2=0.619 MH3=0.143

## 20261111_rep_seed15_dev_typed_walk

- date: 2026-11-11T01:52:29
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 15`
- config: seed 15 dev: designed after seed-13 results, untuned; typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.492 MH2=0.278 MH3=0.083 bridge_exact MH2=0.389 MH3=0.417; typed_walk k20: all=0.571 MH2=0.389 MH3=0.250 bridge_exact MH2=0.389 MH3=0.417; typed_walk_top2 k10: all=0.492 MH2=0.278 MH3=0.083 bridge_exact MH2=0.389 MH3=0.333; typed_walk_top2 k20: all=0.603 MH2=0.556 MH3=0.167 bridge_exact MH2=0.389 MH3=0.333

## 20261111_rep_seed15_test_typed_walk

- date: 2026-11-11T01:52:35
- git HEAD: f3695ea; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/run_typed_walk.py --seed 15`
- config: seed 15 test: designed after seed-13 results, untuned; typed_walk / typed_walk_top2 over the extracted co-mention graph (no gold data), hybrid scorer, k in {10,20}
- cost: 0 USD (local, offline)
- headline: typed_walk k10: all=0.463 MH2=0.476 MH3=0.143 bridge_exact MH2=0.548 MH3=0.464; typed_walk k20: all=0.565 MH2=0.595 MH3=0.250 bridge_exact MH2=0.548 MH3=0.464; typed_walk_top2 k10: all=0.429 MH2=0.381 MH3=0.107 bridge_exact MH2=0.548 MH3=0.286; typed_walk_top2 k20: all=0.537 MH2=0.524 MH3=0.214 bridge_exact MH2=0.548 MH3=0.286

## 20261111_analysis_typed_walk

- date: 2026-11-11T01:53:21
- git HEAD: f01c476; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/analysis_typed_walk.py`
- config: cross-seed typed_walk analysis (test, seeds 13-15); POST-HOC on seed 13; oracle comparison is an ORACLE DIAGNOSTIC
- cost: 0 USD (local, offline)
- headline: typed_walk/k10: all 0.465 (0.456-0.476) MH2 0.357 MH3 0.107 bridge MH2 0.587; typed_walk/k20: all 0.567 (0.551-0.585) MH2 0.556 MH3 0.190 bridge MH2 0.587; typed_walk_top2/k10: all 0.431 (0.415-0.449) MH2 0.278 MH3 0.048 bridge MH2 0.587; typed_walk_top2/k20: all 0.553 (0.537-0.585) MH2 0.524 MH3 0.167 bridge MH2 0.587; consistency {'seed13/k10': '36/36', 'seed13/k20': '36/36', 'seed14/k10': '38/38', 'seed14/k20': '38/38', 'seed15/k10': '36/36', 'seed15/k20': '36/36'}; gaps>0.2: 9

## 20261111_rep_cross_seed_aggregate_r2

- date: 2026-11-11T01:53:46
- git HEAD: f01c476; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/aggregate_seeds.py`
- config: cross-seed aggregate of saved test outputs (seeds 13-15, k=10) and pre-registered claim checks; typed-graph row is an ORACLE DIAGNOSTIC
- cost: 0 USD (local, offline)
- headline: bm25 overall 0.37 (0.36--0.38) MH2 0.13 (0.10--0.17); hybrid overall 0.37 (0.36--0.39) MH2 0.10 (0.05--0.19); ce_rerank overall 0.43 (0.42--0.44) MH2 0.14 (0.10--0.21); graph_local overall 0.39 (0.38--0.40) MH2 0.12 (0.07--0.21); agentic_iter_bm25 overall 0.36 (0.35--0.37) MH2 0.17 (0.12--0.24); router overall 0.36 (0.35--0.37) MH2 0.13 (0.05--0.21); ppr overall 0.27 (0.27--0.29) MH2 0.18 (0.12--0.24); typed oracle p=1.0 MH2 0.50 (0.40--0.62); claims: H1=held, H2=held, H3=held, flat_competitive_single_hop=held, ce_best_overall_via_aggregation=FAILED, no_real_system_solves_three_hop=held, typed_graph_declines_with_precision=FAILED, comention_precision_cost_not_support=held

## Notes on round 3: typed_walk (no new numbers; see the *_typed_walk runs, 20261111_analysis_typed_walk, and *_rep_cross_seed_aggregate_r2)

- The design was fixed in PLAN_round2.md (round 3) and committed (db20ecc) before any typed_walk run. No tuning
  on any seed. Labels: seed 13 test = POST-HOC. Seeds 14/15 = designed after the seed-13 results, untuned.
- No gold data is used by the system: it does not read world.json. It uses the cue parser, the directory types,
  the extracted co-mention graph, and seed_refs. (Corrected 2026-12-26: graph_local also uses seed_refs, and PPR
  only when no directory entity is linked; the frozen agentic_iter, sentence_focus=false, does not.) Gold
  bridge_entities and query.steps are used only to score bridge_exact and path_exact.
- Consistency check: on test questions where typed_walk's parsed path and bridges are exactly right, its full
  support equals the typed-graph oracle (p=1.0, parsed path) on every question
  (seed 13: 36/36; seed 14: 38/38; seed 15: 36/36, at k=10 and k=20).
- Rule 8 (dev minus test above 0.2):
  - seed-13 two-hop (+0.25 to +0.31): matches hybrid's own +0.26 on that slice.
  - seed-15 aggregation (+0.22 to +0.36): matches hybrid's own +0.36 (per-template cause in
    *_rep_dev_test_gap_check).
  - seed-15 two-hop at k=20 (-0.21, dev lower; n=18 dev). No tuning took place, so none of these is overfitting.
- The pre-registered claim checks in *_rep_cross_seed_aggregate_r2 are computed on the original system set
  (typed_walk excluded) and are unchanged. Two seed-13 claims stop being true once typed_walk is counted:
  - typed_walk exceeds ce_rerank overall on all three seeds;
  - typed_walk reaches 0.107 (seed 14) and 0.143 (seed 15) on three-hop at k=10, above the 0.10 line in
    "no real system solves three-hop".
- The "2/16" figure cited in the review (frozen agentic_iter, seed-13 test, bridge found at step 1 on 16 of 42,
  full support on 2 of those 16) is two-hop only (20261111_analysis_mh2_bridge_ranks), not three-hop.

## 20261111_analysis_typed_walk_vs_ce

- date: 2026-11-11T02:07:54
- git HEAD: de7fb30; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/analysis_typed_walk_vs_ce.py`
- config: POST-HOC analysis from saved per-question outputs: paired typed_walk−CE @k=10; POST-HOC combo (classifier→typed_walk on multi_hop else CE); multi-hop anchor-group support
- cost: 0 USD (local, offline)
- headline: seed13: walk-CE overall +0.020 [-0.041,+0.082]; combo overall 0.503; seed14: walk-CE overall +0.054 [+0.000,+0.116]; combo overall 0.497; seed15: walk-CE overall +0.041 [-0.027,+0.102]; combo overall 0.524

## Provenance of typed_walk (rule 10; no new numbers)

Design commit: `db20ecc` (2026-11-11; PLAN_round2.md round-3 section only). Implementation and runs came after
(`f3695ea`, then `beceb64`).

What already existed before `db20ecc` (and was available when the design was written):
- Seed 13: all frozen and POST-HOC runs through commit `853b607` (round 1 systems, round-2 systems including
  hybrid+CE, typed-graph oracle, oracle-bridge merges, uncapped edge ablation, routing ceilings).
- Seeds 14 and 15: baseline and oracle runs through commit `4c26636` (round-1 systems, round-2 systems including
  hybrid+CE, typed-graph oracle, oracle-bridge merges, uncapped edge ablation, cross-seed aggregate).

What did not exist before `db20ecc`: any typed_walk / typed_walk_top2 result. Seed-13 typed_walk test is
POST-HOC; seeds 14/15 typed_walk are "designed after seed-13 results, untuned". The classifier→typed_walk /
hybrid+CE combination in `20261111_analysis_typed_walk_vs_ce` is POST-HOC on every seed (computed from saved
per-question outputs only).

## 20261226_diag_top_neighbor

- date: 2026-12-26T23:07:34
- git HEAD: 314428c; code hash (sha256 of experiments/src/*.py + run_all.py): 9badf3877cc9
- command: `uv run experiments/diag_top_neighbor.py`
- config: GOLD-LABEL DIAGNOSTIC, post hoc (camera-ready Review 1): rank of the true partner among type-matching co-mention neighbors of the gold source, typed_walk's rule; seeds 13-15, test and dev; output `experiments/results/20261226_diag_top_neighbor.json`; script not yet committed (sha256 in the JSON)
- cost: 0 USD (local, offline)
- headline: test, pooled over seeds, bridge hops all: top1 190/294=0.646, top3 246/294=0.837, chance top1 0.166; two_hop_hop1: top1 74/126=0.587, top3 102/126=0.810, chance top1 0.159; three_hop_hop1: top1 51/84=0.607, top3 67/84=0.798, chance top1 0.197; three_hop_hop2: top1 65/84=0.774, top3 77/84=0.917, chance top1 0.146; answer hop (not walked): top1 141/210=0.671, top3 180/210=0.857, chance top1 0.139
