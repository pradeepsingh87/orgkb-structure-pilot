# OrgKB-QA v1: evaluation set for the retrieval-stage pilot

240 template-generated questions over the OrgKB corpus (`data/corpus/docs.jsonl`). Gold labels come from the
ground-truth world (`data/world/world.json`) and the per-document fact map (`data/world/doc_facts.jsonl`).
No LLM was used. Questions are built with a fixed seed (13) and the standard library only.

```
uv run data/scripts/make_eval.py      # writes questions.jsonl and splits/{dev,test}.jsonl (byte-identical across runs)
uv run data/eval/validate_eval.py     # all checks must pass; add --spot 24 to print a stratified spot-check sample

# Replicate corpora (question-generation seed = corpus seed):
uv run data/scripts/make_eval.py --seed 14 --data data/replicates/seed14 --out data/replicates/seed14/eval
uv run data/eval/validate_eval.py --seed 14 --data data/replicates/seed14 --eval data/replicates/seed14/eval --spot 10
```

`--seed`, `--data`, and `--out` / `--eval` default to the primary release (seed 13, `data/`, `data/eval/`).
Regenerating with defaults leaves those three files byte-identical to the committed seed-13 build.

## Composition

| Type | Total | Dev | Test | Templates | Difficulty |
|---|---|---|---|---|---|
| single_hop | 60 | 18 | 42 | 14 | easy 33, medium 27 |
| multi_hop_2 | 60 | 18 | 42 | 13 | medium 14, hard 46 |
| multi_hop_3 | 40 | 12 | 28 | 10 | hard 40 |
| aggregation | 50 | 15 | 35 | 16 | medium 29, hard 21 |
| unanswerable | 30 | 9 | 21 | 9 | medium 22, hard 8 |
| **total** | **240** | **72** | **168** | 62 | |

Each template has three phrasings; one is picked per question with the seeded RNG. Templates are sampled
round-robin so no single relation dominates a type. Splits are stratified by type (30% dev, seed 13). Freeze
`splits/test.jsonl` once experiments start and tune only on dev.

## Record schema (`questions.jsonl`)

- `id`, `question`, `type`, `hops` (1-3 for answerable, number of query steps for aggregation, 0 for unanswerable).
- `answer`: a canonical name (string), a sorted list of names for `aggregation`, or `"UNANSWERABLE"`.
  `answer_ids` holds the canonical ids or literals.
- `query`: an executable form of the question, `{anchor, steps: [[relation, "fwd"|"rev"], ...]}` over world facts.
  The answer and `fact_ids` are the result of executing it.
- `fact_ids`: the facts in chain order (for aggregation, step by step).
- `evidence_groups`: one list per fact, holding **every** document that states that fact directly. A question
  is fully supported when at least one document from each group is retrieved.
- `evidence_doc_ids` (union of the groups) and `evidence_spans` (`fact_id`, `doc_id`, and the sentence stating the fact).
- `indirect_evidence`: documents that state a chain fact only through an indirect reference, plus the `via` fact
  needed to resolve it. These do **not** count toward support.
- `seed_entities`: directory ids named in the question. Bridge entities are never included.
  `seed_refs`: non-directory anchors named in the question (incident ids, skill strings, decision action text).
- `bridge_entities` (multi-hop and multi-step aggregation), `template`, `phrasing`, `difficulty`, and
  `created_by = "template-qgen-v1"`. Unanswerable questions also carry a machine-checkable `premise`.

## How it was built

- **single_hop.** Questions about one fact: manager, team, unique-skill expert, project owner, project lead, team
  lead, team's department, department head, incident project, reporter, resolver, cause, decision maker, and
  sole dependency. Every fact in the world has at least one direct statement.
- **multi_hop_2 and multi_hop_3.** Two- or three-fact chains in which every hop has exactly one answer, for
  example project, then lead, then manager, or incident, then project, then owning team, then department.
  Questions are rejected if they name a bridge entity, the answer, or the anchor again.
- **aggregation.** Set-valued questions such as team members, a team's projects, project contributors, direct
  reports, skill holders, dependents, a project's incident reporters, or the members of the team that owns a
  project. Each answer has at least two items, and there are at most 8 evidence groups.
- **unanswerable.** False premises that can be checked against the world: an incident on a project that had
  none, a dependency of a project with no dependencies (one or two hops), a nonexistent incident id, a skill
  nobody has (also absent from the corpus), a team or manager for people who have none (the CEO and department
  heads), and a real decision action moved onto a different project (marked "hard").

**Difficulty.** For single_hop, "easy" means at least two documents state the fact and "medium" means only one
does. For multi_hop_2, "hard" means some hop is stated in only one document. All multi_hop_3 questions are "hard".
Aggregation is "hard" if it takes more than one step or has more than 4 groups.

## Validation (`validate_eval.py`, all passing)

The validator does not share code with the generator. It checks the following:

- the schema;
- that every referenced document exists;
- that the answer matches the world (it re-executes `query`, requires each hop to have exactly one result, and
  requires the executed facts to equal `fact_ids`);
- that each group is non-empty, that every document in it states the fact per `doc_facts`, and that the group
  is complete;
- that every span appears in its document and mentions both endpoints of its fact;
- that no answer appears verbatim in its question;
- that no bridge name or directory alias appears in the question (case-insensitive, at word boundaries);
- that every seed is named in the question;
- that the unanswerable premises hold in the world (and in the corpus for incident ids and skills);
- exact-text and fact-chain duplicates;
- the type distribution and the split partition.

It also warns about near-duplicates (same type and answer, token Jaccard of at least 0.8). The 6 it flags are
template siblings with different anchors, which are acceptable.

**Manual spot check (24 examples, 5 for each answerable type and 4 unanswerable).** The full evidence
documents were read for every example. All 20 answerable examples are correctly supported, including ones that
depend on nicknames and short forms ("Vale reports to Meilin", "CS sits in the operations org"). For the 4
unanswerable examples, the corpus has no statement of the premise. It does contain hard negatives: Sable is
co-mentioned in an INC-1103 report as a distractor, and the corpus says "Lumen builds on top of Willow", which
is the reverse of the relation asked about.

## Replicates

Two alternate worlds from the same pipeline live under `data/replicates/seed{14,15}/` (corpus seed in
`world.json`). OrgKB-QA for each was generated with `--seed` equal to the corpus seed and written to
`data/replicates/seed{14,15}/eval/`. Type targets, templates, and the 30/70 stratified split rule are identical
to the primary set.

| Release | Questions | Dev / Test | Validator | Near-dup warnings | Multi-hop facts also indirect | Single-doc evidence groups |
|---|---|---|---|---|---|---|
| seed 13 (`data/eval/`) | 240 | 72 / 168 | all 22 checks ok | 6 | 40 / 240 (16.7%) | 150 / 210 |
| seed 14 | 240 | 72 / 168 | all 22 checks ok | 7 | 35 / 240 (14.6%) | 156 / 210 |
| seed 15 | 240 | 72 / 168 | all 22 checks ok | 9 | 51 / 240 (21.2%) | 153 / 210 |

Per-type counts for both replicates match the primary table (60 / 60 / 40 / 50 / 30; splits 18/42, 18/42,
12/28, 15/35, 9/21). Difficulty mixes shift with corpus sparsity (seed 14/15 single_hop: easy 27, medium 33).

**Manual spot check (10 examples per replicate, 2 of each type).** Evidence documents were read for every
example. Seed 14: all 8 answerable questions are correctly supported (including nickname forms such as "Vale"
and "Linnea"); both unanswerables hold (unknown skill "Salesforce administration"; decision action moved onto
Vireo). Seed 15: all 8 answerable questions are correctly supported; both unanswerables hold (Kestrel has no
dependency; Heron has no incident). Observation shared with the primary set: the automatic span picker
sometimes returns a co-mention sentence in the right document rather than the sentence that asserts the
relation (for example a `member_of` line in a wiki page that also contains the `leads_team` sentence). The
evidence group is still correct because `doc_facts` lists the fact on that document.

No hard failures. Near-duplicate warnings are again template siblings with different anchors.

## Known weaknesses

- **Alternative support paths.** Organizational facts are redundant. A person's department can be reached
  through team and then department, or through the management chain and the department head. A team lead's
  manager is also the department head. Only the generator's chain is labeled, so a system that answers through
  another valid path gets no credit for those documents.
- **Lexical overlap with corpus templates.** Several phrasings reuse corpus verbs ("go-to person for", "rolled
  out the fix", "signed off on the plan"), and decision questions repeat the decision's action text almost word
  for word. This probably favors BM25 on single_hop questions.
- **Weak entity anchors.** 76 questions have no directory seed: incident-, skill-, and some decision-anchored
  questions have only `seed_refs`. Entity-linking methods must match incident ids or skill strings lexically.
- **Single-document evidence.** 150 of 210 answerable questions have at least one hop stated in a single
  document, inherited from the corpus's sparsity (most `reports_to` facts appear in one document).
- **Indirect references.** No chain fact is indirect-only. 40 of the 240 multi-hop chain facts (16.7%) are also
  stated indirectly somewhere. Those documents appear in `indirect_evidence` but not in the groups.
- **Debatable unanswerables.** "Which team is Kenji Brennan on?" asks about a department head, and some readers
  would answer "none" rather than treat it as unanswerable. The answer still requires a fact that is never
  stated.
- **Not covered.** Meeting-attribution facts (`decision_meeting`) are not used, because meeting titles repeat
  (for example, there are 4 "Architecture review board" meetings). Single skill lookups are limited to the 13
  unique skills.
