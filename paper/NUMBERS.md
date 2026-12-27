# Number provenance for the paper (camera-ready, updated 2026-12-26)

Every number in the text, abstract, or design-space table, with its location and source. Generated tables
(`tables/main_results.tex`, `replicates.tex`; captions shortened by hand, numbers unchanged) and the figure carry their own provenance header and are not
repeated here. `tables/k_sweep.tex` is no longer included (its numbers that remain are given in the text below).

Section layout: I Intro, II Related, III Design space (Table I), IV Benchmark, V Pilot (A Systems, B Metrics,
C Main results, D Budget/cost/routing, E Co-mention edge quality, F Oracle diagnostics, G Typed walk,
H Held-out replication and dev/test gaps), VI Discussion (A, B Agenda, C Guidance, D Threats), VII Conclusion.

Split/scope labels: "seed-13 test" = one split; "mean over seeds" = mean of the three test splits (seeds 13, 14,
15); "dev+test" = dev and test of one seed pooled (typed-graph oracle only: Fig. 1 on seed 13, C7 on seed 15).

Abbreviations for source files (all under `experiments/results/` unless a path is given):

- TM = `20261111_test_main/metrics.json` (frozen test run, seed 13)
- TMP = `20261111_test_main/posthoc_paired_k5_k20.json` (post-hoc paired bootstrap)
- DM = `20261111_dev_main_r2/metrics.json`
- R2 = `20261111_posthoc_test_round2_systems/metrics.json`; R2P = `20261111_posthoc_round2_postprocessing/metrics.json` (paired vs frozen)
- NC = `20261111_posthoc_test_graph_local_nocap/metrics.json`; NC14 / NC15 = `rep_seed14/15_test_graph_local_nocap`
- RC = `20261111_posthoc_routing_ceilings/metrics.json` (ORACLE, POST-HOC)
- OB = `20261111_test_diag_oracle_bridge/metrics.json`; OBM = `20261111_posthoc_test_oracle_bridge_merges/metrics.json`
- TG = `20261111_posthoc_typed_graph_oracle/metrics.json` (ORACLE, POST-HOC); TG14 / TG15 = `rep_seed14/15_typed_graph_oracle`
- TWC = `20261111_analysis_typed_walk_vs_ce/metrics.json` (POST-HOC: paired typed walk minus Hybrid+CE; classifier combination; seed_refs anchor groups)
- TW = `20261111_analysis_typed_walk/metrics.json` (typed walk; seed 13 POST-HOC, seeds 14/15 untuned held-out); per-seed runs `*_test_typed_walk`
- XS = `20261111_rep_cross_seed_aggregate_r2/metrics.json` (HELD-OUT REPLICATION; claim checks exclude typed walk)
- GAP = `20261111_analysis_mh2_breakdown_r2/metrics.json` and `20261111_rep_dev_test_gap_check/metrics.json`
- TN = `20261226_diag_top_neighbor.json` (POST-HOC gold-label diagnostic, camera-ready)
- CFG = `experiments/configs/frozen.json`; PLAN2 = `experiments/PLAN_round2.md`
- DS = `data/DATASHEET.md`; EQ = `data/kg/extraction_quality.json`; EV = `data/eval/README.md`

## Frozen main results (seed-13 test, k=10)

| Number in paper | Where | Source | Field / raw value |
|---|---|---|---|
| 0.381, CI [0.327, 0.435] (BM25) | abstract, I, V-C, Table III | TM | bm25.k10.overall.full_support = 0.38095 |
| 0.395, CI [0.340, 0.442] (graph-local) | abstract, I, V-C, Table III | TM | graph_local.k10.overall.full_support = 0.39456 |
| 0.374 hybrid; 0.367 router | V-C, Table II (router) | TM | hybrid 0.37415; router 0.36735 |
| 0.354 (agentic-iter) | I, V-C | TM | agentic_iter.k10.overall.full_support = 0.35374 |
| 0.929 / 0.93 single-hop | V-C, Table I, Table II | TM | bm25.k10.single_hop = 0.92857 (hybrid same) |
| 0.119 (5 of 42) BM25 two-hop, best frozen | V-C, Table II | TM | bm25.k10.multi_hop_2 = 0.11905 |
| 0 three-hop, all frozen | V-C | TM | *.k10.multi_hop_3 = 0.0 |
| 0.457 vs 0.371, +0.086 [0.000, 0.171] aggregation (0.46 in Table I) | V-C, Table I | TM | paired_diff graph_local-hybrid.aggregation |
| AUROC 0.60-0.64 (BM25 0.601, dense 0.636) | Table I | TM | abstention_signal.*.auroc |
| 21 unanswerable; 147 answerable | V-B (21), V-D (147) | TM | n_unanswerable_excluded; n_answerable |
| 3 steps on every test question; no co-mention edges | V-A | TM; CFG | steps_hist {3: 147}; agentic_iter.edge_filter = null |

## Post-hoc baselines (seed-13 test, k=10)

| Number | Where | Source | Field |
|---|---|---|---|
| 0.435 [0.388, 0.490] Hybrid+CE; +0.061 [0.020, 0.102] | V-C | R2; R2P | ce_rerank.k10.overall = 0.43537 |
| 0.571, +0.200 [0.086, 0.343] CE aggregation; Table I 0.57 | V-C, Table I, Table II | R2; R2P | ce_rerank.k10.aggregation = 0.57143 |
| 0.415 Graph-local (BM25) | V-C | R2 | graph_local_bm25.k10.overall = 0.41497 |
| 0.167 two-hop Agentic-iter (BM25); +0.048 [-0.048, 0.143] vs BM25 | V-C, V-F, Table I ("baselines <= 0.17") | R2; R2P | agentic_iter_bm25.k10.multi_hop_2 = 0.16667; paired_vs_frozen.k10.agentic_iter_bm25-bm25.multi_hop_2 |
| 0.265, -0.109 [-0.184, -0.041]; single-hop 0.667 (PPR) | abstract, I, V-C | R2; R2P | ppr.k10.overall = 0.26531 |
| PPR cross-seed two-hop mean 0.18 | V-E, Table IV | XS / replicates.tex | ppr MH2 0.18 (0.12-0.24) |

## Budget, cost, routing (V-D)

| Number | Where | Source | Field |
|---|---|---|---|
| +0.048 [0.007, 0.095]; +0.034 [0.007, 0.061] vs hybrid, k=20 | V-D | TMP | k20.agentic_iter-hybrid / graph_local-hybrid overall |
| 0.463 BM25 k=20; -0.007, -0.020 vs BM25 | V-D | TM; TMP | bm25.k20.overall = 0.46259 |
| <= 3.3 ms; 69 docs; 19 docs over 3 calls, 11.6 ms | V-D | TM | latency / examined / calls |
| 91.8% of 147 | V-D | TM | router_classifier.accuracy = 0.91837 |
| 15.9 vs 19.0 docs; -0.007 [-0.041, 0.020] | Table II; V-D | TM | router / agentic examined; paired router-hybrid |
| per-type ceiling "at most 0.02" at k=10 | V-D | RC | 0.408 - 0.395; 0.456 - 0.435 (per_type_best_system vs best_single_system) |
| per-type at k=20 adds 0.03 | V-D | RC | k20: 0.497 - 0.463 = 0.034; 0.517 - 0.483 = 0.034 |
| ceilings exclude typed walk | V-D | RC | computed before typed walk existed |

## Co-mention edge quality (V-E)

| Number | Where | Source | Field |
|---|---|---|---|
| 0.083 / 0.160 / 0.689 traversed-edge precision | V-E | NC | used_edge_precision for min_weight 1 / 3 / 8 |
| 320 / 295 / 70 docs | V-E, Table II | NC | examined = 320.1 / 294.5 / 70.476 |
| 0.381 / 0.381 / 0.395; +0.014 [0.000, 0.034] | V-E, Table II | NC | full_support; paired w8 - w1 |
| replicates agree | V-E | NC14, NC15 | identical support w1 vs w8 |
| 93% of edges match no relation | VI-A | EQ | 1 - edges["weight>=1"].precision (0.0699) |

## Oracle diagnostics (V-F)

| Number | Where | Source | Field |
|---|---|---|---|
| 0.429 / 0.857 gold-bridge two-hop, seed-13 test, k=10 / 20 | V-F, Table II | OB; OBM | step-1-first |
| "at most 0.167 and 0.262" for frozen and post-hoc baselines | V-F | R2; TM | agentic_iter_bm25 k10 MH2 0.16667; agentic_iter/router k20 MH2 0.26190 |
| 0.405-0.429, 0.690-0.857 across merges | V-F | OBM | interleave / rrf / step1_first |
| 0.250 / 0.393 three-hop gold bridges | V-F | OB | oracle_bridge.k10/k20.multi_hop_3 |
| 357 edges, 13 relations; 69 of 70 test paths parsed | V-F | TG | n_typed_edges; parse_accuracy test |
| same documents as gold-bridge interleave on 100/100 | V-F | TG | sanity_check |
| bridge accuracy 1.00 / 0.94 / 0.69 / 0.47 (seed-13 test, two-hop) | V-F | TG | curves.hybrid.parsed.p*.k10.multi_hop_2.test.bridge_exact = 1.0 / 0.9429 / 0.6905 / 0.4667 |
| full support 0.405 / 0.381 / 0.271 / 0.181 (seed-13 test) | V-F | TG | ...test.full_support |
| dev+test 0.533 to 0.307 (Fig. 1) | V-F | TG | ...devtest.full_support p1.0 / p0.5 |
| 0.50 (0.40 to 0.62), test p=1.0 mean over seeds | V-F, Table IV | XS | typed_graph_oracle_p1_mh2_test_k10 = 0.405 / 0.476 / 0.619 |

## Typed walk (V-G; seed 13 POST-HOC, seeds 14/15 untuned held-out; test, k=10 unless stated)

| Number | Where | Source | Field |
|---|---|---|---|
| 1.7 calls, 13 docs | V-G | TW | per_seed.13.typed_walk/k10.calls = 2.673, which counts the graph walk as one call; ranked retrieval calls = 1.673; examined = 12.565 |
| 0.456 [0.395, 0.517], 0.476, 0.463 overall | V-G | TW | per_seed.*.typed_walk/k10.overall |
| mean 0.46 (0.46-0.48) overall | abstract, I, Table IV | TW | cross_seed.typed_walk/k10.overall.mean = 0.46485 |
| CE 0.435, 0.422, 0.422; CE mean 0.43 | abstract, I, Table IV (mean); per seed in Table II as 0.42 to 0.44 | XS | ce_rerank k10 overall per seed |
| BM25 mean 0.37; BM25 two-hop mean 0.13 | abstract, I, Table II (two-hop), Table IV | XS / replicates.tex | bm25 |
| vs BM25: +0.075 [0.014, 0.136], +0.095 [0.048, 0.143], +0.102 [0.048, 0.163] | V-G | TW | per_seed.*.paired.typed_walk-bm25.overall |
| two-hop 0.310, 0.286, 0.476; mean 0.36 (0.29-0.48) | abstract, I, V-G, Table I (0.31), Table II (0.36), Table IV | TW | per_seed.*.multi_hop_2; cross_seed mean 0.35714 |
| two-hop vs BM25: +0.190 [0.048, 0.357], +0.190 [0.071, 0.333], +0.310 [0.190, 0.452] | V-G | TW | paired.typed_walk-bm25.multi_hop_2 |
| three-hop 0.071, 0.107, 0.143; mean 0.11; CI lower bound 0 vs BM25 | abstract, I, V-G, V-H | TW | multi_hop_3; paired ci95 lower = 0.0 |
| bridge accuracy two-hop 0.587 (0.548-0.619); three-hop 0.429 | V-G | TW | cross_seed.typed_walk/k10.bridge_exact |
| equals oracle where path and bridges correct, every question | V-G | TW | consistency_bridge_exact_vs_oracle_p1: 36/36, 38/38, 36/36 |
| top-2 variant 0.43 overall, 0.28 two-hop (test, mean over seeds) | V-G | TW | cross_seed.typed_walk_top2/k10: overall.mean = 0.43084; multi_hop_2.mean = 0.27778 |
| oracle two-hop gain recovered 0.65 (0.56-0.71) | V-G | TW | fraction_of_oracle_gain_recovered.multi_hop_2 mean 0.6455, per seed 0.714 / 0.556 / 0.667 |
| typed walk higher than every baseline overall, every seed | V-H | XS per_seed_all_k vs TW | typed walk 0.456 / 0.476 / 0.463 vs max baseline 0.435 / 0.422 / 0.422 (the Walk/CE router is higher still, TWC) |

## Typed walk vs Hybrid+CE and classifier combination (abstract, I, V-G, Table II, VII; POST-HOC, k=10, test)

| Number | Where | Source | Field |
|---|---|---|---|
| walk - CE overall +0.020 [-0.041, 0.082], +0.054 [0.000, 0.116], +0.041 [-0.027, 0.102] ("not significant per corpus") | abstract, I, V-G | TWC | paired_typed_walk_minus_ce.{13,14,15}.overall |
| walk - CE two-hop +0.214, +0.167, +0.262 (CIs exclude 0) | V-G, VII | TWC | ...multi_hop_2: [0.071, 0.381], [0.048, 0.310], [0.119, 0.405] |
| walk - CE aggregation -0.200 (seed 13), -0.171 (seed 15) significant; seed 14 -0.086 [-0.200, 0.029] | V-G | TWC | ...aggregation |
| Walk/CE router (combo) 0.503, 0.497, 0.524 overall ("0.50 to 0.52") | abstract, I, V-G, Table II | TWC | combo.{13,14,15}.overall |
| Walk/CE router (combo) - CE +0.068 [0.020, 0.116], +0.075 [0.034, 0.122], +0.102 [0.054, 0.150] | I, V-G, VII | TWC | combo.*.paired_minus_ce.overall |
| Walk/CE router (combo) 34 docs examined | V-G | TWC | combo.*.examined = 33.37 / 33.99 / 33.71 |
| anchors among 210 multi-hop test questions: directory 96 (46%), incident 79 (38%), skill/decision 35 (17%) | V-A | TWC | anchors.*.{directory, incident, non_incident_seed_ref}.n_multi_hop summed over seeds |
| typed walk designed after seed-13 results and replicate baseline/oracle runs; design commit db20ecc precedes any typed-walk run | I, V-G, Table IV | RUN_LOG "Provenance of typed_walk" | db20ecc < f3695ea < beceb64 |

## Top typed co-mention neighbor diagnostic (V-G, Table II; POST-HOC, gold-label, test pooled over seeds 13-15)

Fields are under `results.test.pooled.bridge_hops` of TN unless noted. CI: question-level bootstrap, 10,000 resamples.

| Number | Where | Source | Field |
|---|---|---|---|
| 190 of 294 = 64.6%, CI [59.2, 69.9] | V-G, Table II | TN | all.top1_count / n_hops; top1 = 0.6463; top1_ci95 = [0.5915, 0.6990] |
| top 3: 246 = 83.7% | V-G | TN | all.top3_count; top3 = 0.8367 |
| chance 16.6% | V-G, Table II | TN | all.chance_top1 = 0.1664 |
| per seed 65.3%, 65.3%, 63.3% | V-G | TN | results.test.seed{13,14,15}.bridge_hops.all.top1 (64/98, 64/98, 62/98) |
| teams 87.4%, projects 65.5%, people 46.0% | V-G | TN | by_target_type: 76/87, 57/87, 52/113 (department, 5/7, not reported) |
| owns_project 88.7%, member_of 85.3%, reports_to 7.1% (1 of 14) | V-G | TN | by_relation: 47/53, 29/34, 1/14 |
| strictly heaviest 52.4%; heaviest or tied 76.9% | V-G | TN | derived: top1_strict_count 154/294; top1_tied_count 226/294 |

## Anchors, parser, and summary table (camera-ready)

| Number | Where | Source | Field |
|---|---|---|---|
| typed-walk two-hop support 28 of 63 (seed_refs anchors), 17 of 63 (directory anchors) | V-A | TWC | derived: anchors.*.{incident + non_incident_seed_ref, directory}.multi_hop_2 supported / n: (9/22, 8/21, 11/20), (4/20, 4/21, 9/22) |
| parser exact on 69, 69, 67 of 70 test paths | V-G | TG, TG14, TG15 | parse_accuracy.test.path_exact |
| H1 row: 0.119 vs 0.071 | Table II | TM | bm25 / graph_local k10.multi_hop_2 |
| H3 row: 0.367 vs 0.361; held on both replicates | Table II | TM; XS | router 0.36735; router_oracle 0.36054; checks.{14,15}.H3.verdict = supported |
| 10,000 question-level resamples (top-neighbor diagnostic) | V-B | TN | config.bootstrap |
| C4 to C8 verdicts | Table II | XS | checks.{13,14,15}; criteria in `experiments/PLAN.md` |
| Hybrid+CE 0.42 to 0.44 | Table II | XS | ce_rerank overall 0.435 / 0.422 / 0.422 |

## Held-out replication and dev/test gaps (V-H)

| Number | Where | Source | Field |
|---|---|---|---|
| 8 conclusions, 6 held, 2 failed (typed walk excluded) | V-H | XS | checks |
| at most 2 of 28 (0.07) three-hop among pre-registered systems | Table II | XS | seed 15 agentic_iter / router 0.0714 |
| seed-14 CE aggregation +0.086 [-0.029, 0.200] | V-H, Table II | XS | ce_best_overall_via_aggregation |
| seed-15 three-hop 0.175 -> 0.080 (dev+test pooled, k=10) | V-H, Table II | XS; TG15 | typed_graph_declines_with_precision |
| 0.500 (9/18) vs 0.048 (2/42) | V-H | DM; TM | agentic_iter k10 multi_hop_2 |
| hard two-hop 34/42 test vs 12/18 dev | V-H | GAP | template counts |

## Benchmark and graph statistics (IV)

| Number | Where | Source | Field |
|---|---|---|---|
| 60 people, 3 departments, 8 teams; 15 projects, 12 dependency edges; 16 meetings, 25 decisions, 12 incidents | IV-A | DS | Section 2 |
| 471 facts, 17 relation types; 476 docs, 44,541 words; seven types | IV-A | DS | Section 2 |
| 80 indirect references; 106 distractor-only docs; 254 of 471 single-document facts | IV-A | DS | Section 2 |
| replicate corpora 488 / 500 docs | IV-A | replicate datasheets | n_docs |
| 86 entities, 86 nodes, 3,262 edges; mention P 0.988, R 0.989 | IV-B | DS; EQ | mention.all |
| 228 true pairs; edge precision 0.070, recall 1.000; 0.071 on replicates | IV-B | EQ | edges["weight>=1"] |
| team mention recall 0.853; indirect fact-entity recall 0.727 | VI-B | EQ | mention.team.recall; fact_entity_recall.indirect |
| 240 questions, 62 templates; 60/60/40/50/30; 72 dev / 168 test; 147 answerable test | IV-C | EV | composition |
| 20 spot-checked correct | IV-D | EV | spot check |
| 42 two-hop / 28 three-hop per test split | VI-D | EV; TM | n per type |

## Configuration and reproducibility values (V-A, V-B)

| Number | Where | Source | Field |
|---|---|---|---|
| BM25 k1 = 1.5, b = 0.75; RRF constant 60 | V-A | CFG | bm25; k_rrf |
| graph-local 5 neighbors, weight >= 8 | V-A | CFG | graph_local |
| agentic: read 2, up to 3 entities, 3 steps, half from step 1 | V-A | CFG | read_m, max_new, merge_scheme = step1_first |
| 40 / 288 grid configurations | V-A | `20261111_dev_tune_r3` | grid sizes |
| CE depth 50; PPR damping 0.5 | V-A | PLAN2 | items 3, 4 |
| bootstrap 1000 resamples, seed 13 | V-B | CFG | bootstrap |
