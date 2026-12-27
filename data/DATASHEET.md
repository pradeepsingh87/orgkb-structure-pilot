# Datasheet: OrgKB (synthetic organizational knowledge corpus), v1

Format follows Gebru et al., "Datasheets for Datasets" (CACM 2021). All numbers below are for the
released build (seed 13) and are reproduced exactly by the regenerate command.

**Regenerate everything (offline, about 2 seconds, stdlib only):**

```
uv run data/scripts/regenerate.py
uv run data/scripts/regenerate.py --seed 14 --out data/replicates/seed14
uv run data/scripts/regenerate.py --seed 15 --out data/replicates/seed15
```

This runs `make_world.py`, `make_directory.py`, `make_corpus.py`, `build_graph.py`, `eval_graph.py`, and
`validate.py` in that order. Defaults are `--seed 13` and `--out data/`. Two consecutive runs with the same
seed and output directory produce byte-identical files.

## 1. Motivation

- **Purpose.** OrgKB is a retrieval-stage testbed for comparing flat vector RAG, graph-based RAG over an
  automatically extracted graph, and a deterministic rule-based multi-hop planner on organizational
  questions (single-hop lookups, 2-3 hop relational questions, aggregation). Because the corpus is generated
  from a known world model, the evidence needed for each question is known exactly.
- **Why synthetic.** Real enterprise communications (email, chat, incident tickets) are private and cannot be
  redistributed. A synthetic company gives us full ground truth and no personal data, at the cost of realism
  (see Section 7).
- **Creator.** Pradeep Singh (independent researcher), for the SCSN-AI 2027 workshop submission. No funding.

## 2. Composition

The world is a fictional company, "Corvane Systems". Every name in it is invented.

| Component | File | Count |
|---|---|---|
| People (1 CEO, 3 department heads, 8 team leads, 48 members) | `world/world.json` | 60 |
| Departments / teams | `world/world.json` | 3 / 8 |
| Projects (codenames such as Atlas, Heron), with owner team, lead, cross-team members, dependencies | `world/world.json` | 15 (12 dependency edges) |
| Meetings / decisions / incidents | `world/world.json` | 16 / 25 / 12 |
| Atomic ground-truth facts | `world/world.json` | 471 |
| Documents | `corpus/docs.jsonl` | 476 (44,541 words) |
| Directory entities | `directory/entities.jsonl` | 86 |
| Extracted graph | `kg/` | 86 nodes, 3,262 co-mention edges |

**Fact types (471).** Each fact has an id (`F0001`...), a type, a subject, an object, and the directory
entities it involves. `has_skill` 120, `reports_to` 59, `member_of` 56, `project_member` 52,
`decision_what`, `decision_by`, and `decision_meeting` 25 each, `owns_project` 15, `leads_project` 15,
`depends_on` 12, `incident_project`, `incident_reporter`, `incident_resolver`, and `incident_cause` 12 each,
`leads_team` 8, `team_in_dept` 8, `heads_dept` 3.

**Documents per type.** Every document has 60-250 words (observed range 61-129, mean 94).

| Type | Docs | Mean words | Docs stating no fact (distractors) |
|---|---|---|---|
| email | 136 | 95 | 29 |
| chat_post (channel post with replies) | 118 | 92 | 41 |
| status_report | 75 | 94 | 22 |
| wiki_page | 50 | 94 | 5 |
| announcement | 41 | 90 | 9 |
| meeting_notes | 32 | 93 | 0 |
| incident_report | 24 | 94 | 0 |
| **total** | **476** | **94** | **106** |

Document dates fall between 2026-01-05 and 2026-09-29.

**Record schemas.**

- `corpus/docs.jsonl`: `id, type, title, text, date, author, source="synthetic-orgkb", created_by="template-generator-v1"`.
- `directory/entities.jsonl`: `id, type (person|team|department|project), name, aliases`. It contains no
  relations of any kind.
- `world/doc_facts.jsonl` (evaluation only): `doc_id`, `facts` (facts the document states directly),
  `indirect` (facts stated only through an indirect reference, each with the `via` fact needed to resolve it),
  and `entities` (directory entities the text names on the surface, informal aliases included).
- `kg/mentions.jsonl`: `doc_id, entity_ids, counts`. `kg/entities.jsonl`: `id, type, name, doc_freq,
  mention_count`. `kg/relations.jsonl`: `source, target, type="co_mention", weight (documents), doc_ids`
  (provenance).

**Built-in retrieval difficulty.**

- **Paraphrase.** There are 4-5 sentence templates per fact type, and decisions combine 5 phrasings with
  optional meeting-context clauses.
- **Aliases.** People appear by full name, first name, or nickname ("Oluwaseun"/"Seun"). Teams appear by full
  name, short name, "the X team", or an informal nickname such as "the platform folks". Projects appear as
  "Atlas", "Project Atlas", or "the Atlas project".
- **Indirect references.** There are 80 indirect fact expressions, for example "reports to Roisin Park's
  manager", "Lorenzo from the team that owns Orchid", or "the Heron lead decided to...". Resolving one needs a
  second fact that is usually in another document.
- **Spread and sparsity.** Each fact has a random cap on how many documents may state it. Of the 471 facts,
  254 are stated directly in exactly one document, 130 in two, and 87 in three to seven.
  `reports_to` (54 of 59) and `has_skill` (80 of 120) facts are mostly single-document.
- **Distractors.** Sentences co-mention people, projects, and teams without asserting a relation ("X
  attended the Heron demo", "X asked how CS handles access requests"). 106 documents state no world fact
  directly.

## 3. Collection / generation process

1. `make_world.py` samples the organization from fixed name, codename, and skill lists with
   `random.Random(13)`: the hierarchy, team membership, skills, projects (lead from the owning team, members
   across teams, an acyclic dependency graph), meetings, decisions (decider is the project lead, the owning
   team's lead, or the department head), and incidents. It then derives the 471 atomic facts.
2. `make_directory.py` exports names, types, and official aliases only.
3. `make_corpus.py` builds 442 planned documents (team, project, department, and person wiki pages;
   joiner, kickoff, org, decision, and incident announcements; one set of meeting notes per decision meeting
   plus team syncs; initial and postmortem incident reports; five status reports per project; decision
   follow-up, project, person, and logistics emails; skill Q&A, incident, project, team, and social chat
   threads). Facts are drawn from each document's topic subject to their caps. Any fact still unstated gets a
   dedicated coverage document (34 in this build). Every template lives in the script (`TPL`, `DISTRACT`, `FILLER`). No LLM was
   used anywhere.
4. Every record is marked `source="synthetic-orgkb"` and `created_by="template-generator-v1"`.

## 4. Preprocessing and graph extraction

`build_graph.py` reads only `corpus/docs.jsonl` and `directory/entities.jsonl`. It matches directory names
and aliases in each document's title and text: case-insensitive, at word boundaries, leftmost-longest, and
non-overlapping. Entities co-mentioned in one document get an undirected edge whose weight is the number of
such documents, with the document ids kept as provenance. spaCy NER was not used: names in the text are
always directory names or aliases, and avoiding a model download keeps the pipeline stdlib-only.

**Extraction quality.** `eval_graph.py` computes this from the ground truth and writes it to
`kg/extraction_quality.json`. Mentions are (document, entity) pairs compared with the surface mentions the
generator recorded.

| Scope | Precision | Recall | F1 |
|---|---|---|---|
| Mentions, all | 0.988 | 0.989 | 0.989 |
| Mentions, person | 1.000 | 1.000 | 1.000 |
| Mentions, team | 0.929 | 0.853 | 0.889 |
| Mentions, department | 0.825 | 1.000 | 0.904 |
| Mentions, project | 1.000 | 1.000 | 1.000 |
| Co-mention edges (3,262) vs 228 true relation pairs | 0.070 | 1.000 | 0.131 |
| Edges with weight >= 2 (2,441) | 0.091 | 0.978 | 0.167 |
| Edges with weight >= 3 (1,591) | 0.134 | 0.934 | 0.234 |

Recall of the entities involved in a document's facts is 0.985 for directly stated facts and 0.727 for
indirectly stated ones (an indirectly referenced entity is not named, by design).

How to read these numbers:

- **Mention extraction is near-perfect** because the generator uses only directory names and aliases, and
  first names are unique. This is optimistic compared with real text (see Section 7).
- **Team recall loses** about 15% to informal nicknames that are not in the directory.
- **False positives** come from substring collisions: the channel `#eng-chat` matches "Eng", the skill "A/B
  test design" matches the Design team, "mobile accessibility" matches the Mobile team, and "the ops
  analysts" matches "Ops".
- **Co-mention edges cover nearly every true relation but are untyped and mostly noise** (precision
  0.07-0.13). That is the realistic weakness of co-occurrence graphs and should be stated in the paper.

## 5. Leakage guarantees

- `data/world/` (`world.json`, `doc_facts.jsonl`) is evaluation-only ground truth. Retrieval methods and graph
  construction must never read it.
- `build_graph.py` reads only the corpus and the directory. `validate.py` enforces this in two ways. It
  checks statically that the script never contains the string "world" and imports no generator module. It
  also rebuilds the graph in a temporary sandbox that holds only `corpus/`, `directory/`, and the script,
  and confirms the output is byte-identical.
- The directory holds names, types, and aliases only. It has no managers, memberships, ownership, leads,
  roles, or skills.
- **Caveat:** document metadata (`author`, `date`) is realistic, but `author` correlates with relations (a
  team wiki page is written by a team member, status reports by the project lead, and so on). The extracted
  graph uses text only. Retrieval methods that use `author` should say so.

## 6. License, personal data, and intended uses

- **License:** CC BY 4.0 for the data and MIT for the scripts (both author-generated; no third-party content).
- **Personal data:** none. All people, the company, customers ("Brightwater Logistics", etc.), and projects
  are fictional. Names were assembled from diverse first-name and surname lists, so any match with a real
  person is coincidental.
- **Intended use:** benchmarking retrieval over organizational knowledge, and teaching. It is not suitable
  for estimating absolute performance on real enterprise data.

## 7. Known biases and limitations

- **Template text is far less varied than real communication.** There are only 4-5 phrasings per fact type,
  shared filler sentences recur across many documents, there are no typos, threads, quoting, or attachments,
  and sentences are short and declarative. Lexical retrieval may look better than it would on real data.
- **Mention extraction is optimistic.** Real text has ambiguous first names, misspellings, and people missing
  from the directory. Here first names are unique and every person is in the directory.
- **The org structure is synthetic and static.** It is a clean tree (60 people, uniform team size of 7) with
  no reorganizations, no time-varying facts, no matrix reporting, and no conflicting or outdated statements.
- **Some semantic oddities.** Decision actions and incident symptoms are sampled independently of project
  descriptions, which can produce combinations such as retiring a VPN in favor of a support-chat project.
- **Sparsity.** 254 facts appear in only one document, and most `reports_to` facts are single-document. This
  is deliberate, but it means multi-hop questions over the hierarchy depend heavily on single-document
  recall.
- **Narrow demographics.** Pronouns are she/he/they. Names are deliberately diverse but carry no cultural
  context. Departments follow a tech-company template.

## 8. Maintenance

Versioned in this repository. Change the seed or templates in `data/scripts/` and rerun the regenerate
command. `validate.py` must pass before results are reported.

## 9. Replicates

Seeds 14 and 15 are independent fresh corpora for robustness / held-out analyses. They use the same
generator settings and template sets as seed 13; only `--seed` differs. Layout under each replicate root
mirrors `data/` (`world/`, `corpus/`, `directory/`, `kg/`). Evaluation questions are built separately with
`make_eval.py` against a chosen root.

| | Seed 13 (`data/`) | Seed 14 | Seed 15 |
|---|---|---|---|
| Path | `data/` | `data/replicates/seed14/` | `data/replicates/seed15/` |
| Facts | 471 | 471 | 475 |
| Documents (words) | 476 (44,541) | 488 (46,505) | 500 (47,558) |
| Directory entities | 86 | 86 | 86 |
| Co-mention edges | 3,262 | 3,289 | 3,320 |
| True relation pairs | 228 | 234 | 235 |
| Mentions P / R / F1 | 0.988 / 0.989 / 0.989 | 0.986 / 0.990 / 0.988 | 0.991 / 0.985 / 0.988 |
| Team mention F1 | 0.889 | 0.903 | 0.879 |
| Edge P @ weight≥1 | 0.070 | 0.071 | 0.071 |
| Fact-entity recall (direct / indirect) | 0.985 / 0.727 | 0.989 / 0.728 | 0.985 / 0.667 |

All three builds pass `validate.py`. Mention extraction stays near-ceiling; co-mention edge precision remains
~0.07. Small count differences (docs, facts, edges) come only from RNG sampling of memberships,
dependencies, coverage docs, and phrasing.
