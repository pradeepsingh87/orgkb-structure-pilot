# Round 2 plan (response to review round 1), seed-13 corpus

All analyses below come after the freeze. Results on the seed-13 test split are labeled **POST-HOC** in
RUN_LOG.md and in result folder names (`<date>_posthoc_*`). The frozen results (`20261111_test_main`,
`20261111_test_ablation_edges*`) are not modified. No new hyperparameters are tuned in this round: every system
uses the frozen values, or fixed values stated here. This avoids single-dev-split tuning (rule 7). Each new system
is also run on dev, and any dev/test gap above 0.2 on a type slice is investigated before reporting (rule 8).
Fresh held-out corpora (generator seeds 14, 15) are a separate later step.

## Labels

- **System:** deployable; reads only corpus, directory, extracted kg, and question text / `seed_refs`.
- **ORACLE DIAGNOSTIC (upper bound, not a method):** reads gold labels (`data/world/world.json`, `bridge_entities`,
  or the gold type). It is labeled so in every table, figure, and log entry (rule 9).
- **POST-HOC:** evaluated on the seed-13 test split after the configuration was frozen.

## Metrics (unchanged from round 1)

- full_support@k (primary) and group_recall@k on answerable questions, per type and overall; k in {5, 10, 20}.
- 95% percentile bootstrap CIs, 1000 resamples, seed 13, stratified by type. Paired across systems.
- **Cost definitions (rule 6):**
  - *Retrieval call:* one ranked query against the document index. A hybrid query counts as 1. Each graph
    traversal or PPR solve also counts as 1 call.
  - *Reranker scoring:* reported separately as the number of (query, document) pairs scored by the cross-encoder.
  - *Documents examined:* the number of distinct documents whose content or score the controller inspects
    beyond the index scan. Flat retrievers: k. Cross-encoder: 50, the reranked pool. graph_local: the candidate
    pool. agentic_iter and oracle-bridge: the union of per-step top-k lists. PPR: the documents with nonzero PPR
    mass (the candidate set it ranks).
  - *Latency:* wall-clock per query on CPU, excluding index build.

## Items

1. **Typed-graph oracle (ORACLE DIAGNOSTIC).** Gold typed graph from `world.json`, restricted to the chain
   relations used by multi-hop questions. The relation path is parsed from the question text by deterministic
   regex rules: a typed state machine walks relation cue words outward from the anchor. The rules are written
   from dev questions only, and parse accuracy (exact match of `query.steps`) is reported for dev and test
   separately. The anchor is the incident id, skill, or decision action from `seed_refs`, else the gazetteer
   entity. The graph is traversed to get the bridge entities. Retrieval uses the hop query
   q_i = question + names of bridges 1..i (as in oracle-bridge). Each hop gets an equal share of the k slots
   (round-robin interleave of the hop rankings = fair slot allocation). The base retriever is hybrid or BM25.
   Corruption: typed-edge precision p in {1.0, 0.9, 0.7, 0.5} (a fraction 1-p of edges gets a wrong same-type
   target; for `has_skill` the person endpoint is replaced) and a recall-loss variant (30% of edges dropped).
   There are 5 corruption draws (seeds 13-17); per-question full support is averaged over draws, then
   bootstrapped. When a traversal breaks, the controller uses only the bridges found so far. Evaluated on
   dev+test multi-hop (60 two-hop, 40 three-hop; no tuning is involved, so dev is as valid as test) and test
   alone. Also reported: the gold-path variant (gold `query.steps` instead of the parse).
2. **Edge ablation without the neighbor cap.** graph_local with max_neighbors=None and min_weight in {1, 3, 8}
   (other parameters frozen). Edge precision of the edges actually used: (seed, neighbor) edges traversed,
   against the true relation pairs defined in `data/scripts/eval_graph.py`. It is computed only for this
   analysis and is micro-averaged over unique edges and per question.
3. **Stronger flat baselines, and BM25-based structured variants.** ce_rerank: cross-encoder
   `cross-encoder/ms-marco-MiniLM-L-6-v2` (rev 233902d) reranks the hybrid top 50. dense_bge:
   `BAAI/bge-small-en-v1.5` (rev 5c38ec7), cosine, with the BGE query instruction prefix. graph_local_bm25 and
   agentic_iter_bm25: frozen hyperparameters with BM25 as the base ranker.
4. **PPR (HippoRAG-style, no LLM).** Personalized PageRank over the co-mention entity graph (edge weight =
   co-mention count), damping 0.5 (probability of following an edge), power iteration to 1e-10. Restart
   distribution is uniform over the gazetteer-linked question entities. If there are none, the entities of the
   `seed_refs` documents are used; if there are still none, the system falls back to hybrid. Document score is
   the sum of PPR over the document's mentioned entities; ties are broken by the hybrid score.
5. **Routing ceilings (ORACLE DIAGNOSTIC, POST-HOC),** from saved per-question outputs. The per-type
   best-system ceiling picks the best system per gold type on test. The per-question any-system ceiling counts a
   question as supported if any system supports it. Computed over the 5 round-1 deployable systems, and over
   those plus the round-2 systems.
6. **Oracle-bridge merge variants (ORACLE DIAGNOSTIC):** step-1-first (round 1), RRF, and interleave (equal
   slots), at k = 10 and 20, on dev and test.

## Outputs

`paper/tables/round2.tex` (new baselines, PPR, and BM25-based variants; full_support@10 by type and overall),
`paper/tables/k_sweep.tex` (regenerated with a post-hoc block), and `paper/figures/typed_graph_curve.pdf`.
Reproduce: `uv run experiments/run_round2.py`.

## Round 3: typed_walk (deployable typed bridge walk), fixed before any run

Labels: seed-13 test = POST-HOC. Seeds 14/15 = "designed after seed-13 results, untuned" (new method,
no tuning on any seed). Run IDs: `20261111_posthoc_{dev,test}_typed_walk` (seed 13; dev is not labeled
post-hoc but was never used for tuning) and `20261111_rep_seed{14,15}_{dev,test}_typed_walk`.

Mechanism. Same as TypedGraphRetriever: hop 0 queries the question; hop i queries the question plus the names
of bridges 1..i; hop rankings are merged with equal slots (interleave). Scorer: hybrid (frozen k_rrf = 60).
The bridges are resolved without gold data:
- **Path:** the same deterministic cue parser (`parse_path`) from typed_oracle.py, unchanged.
- **Anchor:** without world.json. A seed_ref matching `INC-\d+` is an incident. Otherwise a non-directory
  seed_ref is a skill if the question has an EXPERT cue, a decision if it has a DECIDE cue, and unknown if it
  has neither. Otherwise the anchor is the first gazetteer-linked entity, typed from the directory.
- **Walk:** over the extracted co-mention graph (`data/kg/relations.jsonl`), one hop per parsed step except
  the last (the last step's target is the answer, not a bridge).
  - At each hop, the required target type is the one in TRANSITIONS: person, team, department, or project.
  - The candidates are the current node's co-mention neighbors whose directory type matches, excluding nodes
    already on the path.
  - The pick is the highest edge weight; ties go to the lexicographically smallest entity id.
  - For a non-directory anchor (incident, skill, decision), the neighbors are the directory entities in the
    documents that contain the seed_ref string, weighted by the number of such documents.
  - If the required type is not a directory type, or no candidate exists, the walk stops. The remaining hops
    are dropped, so with no bridges the system reduces to hybrid.
- **All question types:** the system runs on every question. A parse with fewer than 2 steps means no bridge,
  so the result is plain hybrid.

typed_walk_top2. The same walk, carrying the top-2 candidates per hop.
- The hop-i frontier is the 2 best type-matching neighbors of any hop-(i-1) frontier node, scored by the max
  edge weight; ties as above.
- Hop i issues one query per frontier candidate: question + top-1 bridges 1..i-1 + candidate.
- The two candidate rankings are interleaved within the hop's slot share, then hops are interleaved.

Cost: calls = queries issued + 1 (the walk); docs examined = union of per-query top-k.

Evaluation (test, k = 10 and 20, seeds 13/14/15):
- Full support by type and overall, with stratified bootstrap CIs.
- Paired differences vs BM25 and hybrid from the frozen main-run per-question files.
- bridge_exact: the resolved top-1 bridge list equals the gold `bridge_entities` (gold labels used for scoring
  only). Also hop-1 accuracy, and for top2, gold bridges within the carried candidates.
- Oracle comparison: the typed-graph oracle's test-scope full support, linearly interpolated at typed_walk's
  bridge_exact, over that seed's (bridge_exact, full_support) points for p in {1.0, 0.9, 0.7, 0.5} (seed 13) or
  {1.0, 0.7, 0.5} (seeds 14/15). Clamped to the measured range.
