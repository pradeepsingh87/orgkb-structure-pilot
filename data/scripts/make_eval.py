# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build OrgKB-QA from the ground-truth world: uv run data/scripts/make_eval.py

Every question carries an executable `query` (anchor + relation steps over world facts). The answer and the
ordered `fact_ids` are the result of executing that query, so validate_eval.py can recompute both.
Evidence groups list the documents that state each fact directly (doc_facts.jsonl `facts`); documents that
state a fact only through an indirect reference are kept separately in `indirect_evidence`.

Defaults (seed 13, data/, data/eval/) keep the primary release byte-identical. For a replicate:

  uv run data/scripts/make_eval.py --seed 14 --data data/replicates/seed14 --out data/replicates/seed14/eval
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

CREATED_BY = "template-qgen-v1"
DEFAULT_DATA = Path(__file__).resolve().parent.parent
TARGETS = {"single_hop": 60, "multi_hop_2": 60, "multi_hop_3": 40, "aggregation": 50, "unanswerable": 30}
DEV_SHARE = 0.30
AGG_MAX_GROUPS = 8
SENT = re.compile(r"(?<=[.!?])\s+|\n+")

# Module state filled by load_world / reset_state (keeps the original call sites compact).
SEED = 13
DATA = DEFAULT_DATA
OUT = DEFAULT_DATA / "eval"
W = DOCS = DIR = {}
P = T = D = PR = DEC = INC = F = {}
DIRECT = INDIRECT = defaultdict(list)
SPAN_FORMS = {}
rng = random.Random(SEED)
questions, seen_keys, seen_text = [], set(), set()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build OrgKB-QA from a world model.")
    p.add_argument("--seed", type=int, default=13, help="RNG seed for question generation (default: 13).")
    p.add_argument("--data", type=Path, default=None,
                   help="Input root with world/, corpus/, directory/ (default: data/).")
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory for questions.jsonl and splits/ (default: <data>/eval).")
    return p.parse_args(argv)


def load_world(data: Path):
    global W, DOCS, DIR, P, T, D, PR, DEC, INC, F, DIRECT, INDIRECT, SPAN_FORMS
    W = json.loads((data / "world/world.json").read_text())
    DOCS = {d["id"]: d for d in map(json.loads, (data / "corpus/docs.jsonl").read_text().splitlines())}
    DF = [json.loads(l) for l in (data / "world/doc_facts.jsonl").read_text().splitlines()]
    DIR = {e["id"]: e for e in map(json.loads, (data / "directory/entities.jsonl").read_text().splitlines())}
    P = {p["id"]: p for p in W["people"]}
    T = {t["id"]: t for t in W["teams"]}
    D = {d["id"]: d for d in W["departments"]}
    PR = {p["id"]: p for p in W["projects"]}
    DEC = {d["id"]: d for d in W["decisions"]}
    INC = {i["id"]: i for i in W["incidents"]}
    F = {f["id"]: f for f in W["facts"]}
    DIRECT, INDIRECT = defaultdict(list), defaultdict(list)
    for r in DF:
        for fid in r["facts"]:
            DIRECT[fid].append(r["doc_id"])
        for ind in r["indirect"]:
            INDIRECT[ind["fact"]].append({"doc_id": r["doc_id"], "via": ind["via"]})
    for v in DIRECT.values():
        v.sort()
    SPAN_FORMS = {}
    for pid, p in P.items():
        SPAN_FORMS[pid] = [p["name"], p["first"]] + ([p["nickname"]] if p["nickname"] else [])
    for tid, t in T.items():
        SPAN_FORMS[tid] = [t["name"], t["short"], *t["informal"]]
    for did, d in D.items():
        SPAN_FORMS[did] = [d["name"], *d["aliases"]]
    for pid, p in PR.items():
        SPAN_FORMS[pid] = [p["name"]]


def reset_state(seed: int):
    global SEED, rng, questions, seen_keys, seen_text
    SEED = seed
    rng = random.Random(SEED)
    questions, seen_keys, seen_text = [], set(), set()


# ---------------------------------------------------------------- query execution over world facts
def execute(anchor, steps):
    """Follow relation steps from an anchor. Returns (answers, facts used per step)."""
    frontier, used = {anchor}, []
    for rel, direction in steps:
        nxt, hit = set(), []
        for f in W["facts"]:
            if f["type"] != rel:
                continue
            src, dst = (f["s"], f["o"]) if direction == "fwd" else (f["o"], f["s"])
            if src in frontier:
                nxt.add(dst); hit.append(f["id"])
        frontier, used = nxt, used + [sorted(hit)]
    return frontier, used


def decisions_matching(action, project):
    return sorted(d["id"] for d in W["decisions"] if d["text"] == action and d["project"] == project)


# ---------------------------------------------------------------- surface forms
def name(x):
    if x in P: return P[x]["name"]
    if x in T: return T[x]["name"]
    if x in D: return D[x]["name"]
    if x in PR: return PR[x]["name"]
    return x  # incident id or literal (skill, cause)


def surf(x):
    """A directory-listed surface form for an entity named in a question."""
    if x in T:
        return rng.choice([T[x]["name"], f"the {T[x]['short']} team"])
    if x in PR:
        n = PR[x]["name"]
        return rng.choice([n, f"Project {n}", f"the {n} project"])
    return name(x)


def action(dec_id):
    d = DEC[dec_id]
    return d["text"].format(P=PR[d["project"]]["name"])


def forms(eid):
    e = DIR[eid]
    return [e["name"], *e["aliases"]]


def mentions(text, form):
    return re.search(r"(?<!\w)" + re.escape(form) + r"(?!\w)", text, re.I) is not None


def cap(s):
    return s[0].upper() + s[1:]


def endpoint_forms(fact, side):
    x = fact[side]
    if x in SPAN_FORMS:
        return SPAN_FORMS[x]
    if x in DEC:
        d = DEC[x]
        return [d["text"].split("{P}")[0].strip() or d["text"].split("{P}")[1].strip()]
    return [x]


def find_span(doc_id, fid):
    f, doc = F[fid], DOCS[doc_id]
    sents = [s.strip() for s in SENT.split(doc["title"] + "\n" + doc["text"]) if s.strip()]
    a, b = endpoint_forms(f, "s"), endpoint_forms(f, "o")
    if f["type"] == "decision_meeting":
        b = [W["meetings"][int(f["o"].split("_")[1]) - 1]["title"]]
    for s in sents:
        if any(mentions(s, x) for x in a) and any(mentions(s, y) for y in b):
            return s
    if f["type"] == "decision_meeting":  # stated by the meeting notes document itself
        for s in sents:
            if any(mentions(s, x) for x in a):
                return s
    return None


def build(qtype, template, phrasings, anchor, steps, seeds, refs=(), anchor_desc=None, premise=None):
    """Execute the query, check constraints, and return a question record (or None if it is unusable)."""
    answers, used = execute(anchor, steps)
    fact_ids = [fid for step in used for fid in step]
    if qtype == "unanswerable":
        if answers or (premise and not premise_holds(premise)):
            return None
        answer, answer_ids, fact_ids, bridges = "UNANSWERABLE", [], [], []
    else:
        if not answers or any(len(DIRECT[f]) == 0 for f in fact_ids):
            return None
        if qtype == "aggregation":
            if len(answers) < 2 or len(fact_ids) > AGG_MAX_GROUPS:
                return None
            answer_ids = sorted(answers, key=name)
            answer = [name(a) for a in answer_ids]
        else:
            if any(len(step) != 1 for step in used):  # every hop must be functional
                return None
            answer_ids = [next(iter(answers))]
            answer = name(answer_ids[0])
        # bridges = entities reached at intermediate steps
        bridges, frontier = [], {anchor}
        for i, step in enumerate(steps[:-1]):
            frontier, _ = execute(anchor, steps[: i + 1])
            bridges += sorted(frontier)
        if set(answer_ids) & ({anchor} | set(bridges)) or anchor in bridges:
            return None
    key = (qtype, template, anchor, tuple(fact_ids)) if fact_ids else (qtype, template, anchor, tuple(seeds))
    if key in seen_keys:
        return None
    order = list(range(len(phrasings)))
    rng.shuffle(order)
    for k in order:
        q = cap(phrasings[k])
        if q.lower() in seen_text:
            continue
        if any(mentions(q, n) for n in (answer if isinstance(answer, list) else [answer]) if n != "UNANSWERABLE"):
            continue
        if any(mentions(q, form) for b in bridges if b in DIR for form in forms(b)):
            continue
        if not all(any(mentions(q, form) for form in forms(s)) for s in seeds):
            continue
        break
    else:
        return None
    seen_keys.add(key); seen_text.add(q.lower())
    groups = [DIRECT[f] for f in fact_ids]
    rec = {
        "id": None, "question": q, "answer": answer, "answer_ids": answer_ids, "type": qtype,
        "hops": {"single_hop": 1, "multi_hop_2": 2, "multi_hop_3": 3}.get(qtype, len(steps) if fact_ids else 0),
        "template": template, "phrasing": k,
        "query": {"anchor": anchor, "steps": [list(s) for s in steps], **({"anchor_desc": anchor_desc} if anchor_desc else {})},
        "fact_ids": fact_ids, "evidence_groups": groups,
        "evidence_doc_ids": sorted({d for g in groups for d in g}),
        "evidence_spans": [{"fact_id": f, "doc_id": d, "span": find_span(d, f)} for f, g in zip(fact_ids, groups) for d in g],
        "indirect_evidence": [{"fact_id": f, **x} for f in fact_ids for x in INDIRECT.get(f, [])],
        "seed_entities": sorted(seeds), "seed_refs": list(refs), "bridge_entities": bridges,
        "difficulty": None, "created_by": CREATED_BY,
    }
    if premise:
        rec["premise"] = premise
    rec["difficulty"] = difficulty(rec)
    return rec


def difficulty(r):
    if r["type"] == "unanswerable":
        return "hard" if r["premise"]["kind"] in ("decision_swap", "project_dependency_none_2hop") else "medium"
    thin = min(len(g) for g in r["evidence_groups"]) == 1
    if r["type"] == "single_hop":
        return "medium" if thin else "easy"
    if r["type"] == "multi_hop_2":
        return "hard" if thin else "medium"
    if r["type"] == "multi_hop_3":
        return "hard"
    return "hard" if len(r["query"]["steps"]) > 1 or len(r["evidence_groups"]) > 4 else "medium"


def premise_holds(pr):
    k = pr["kind"]
    if k == "decision_swap":
        return not decisions_matching(pr["action_template"], pr["project"])
    if k == "unknown_incident":
        return pr["incident"] not in INC and not any(pr["incident"] in d["text"] for d in DOCS.values())
    if k == "unknown_skill":
        return not any(pr["skill"].lower() in (d["title"] + d["text"]).lower() for d in DOCS.values())
    return True


def has_team(x):
    return P[x]["team"] is not None


def unique_skills():
    holders = defaultdict(list)
    for p in W["people"]:
        for s in p["skills"]:
            holders[s].append(p["id"])
    return holders


def m2(tpl, phr, anchor, steps, seeds, refs=()):
    return lambda: build("multi_hop_2", tpl, phr(), anchor, steps, seeds, refs)


def m3(tpl, phr, anchor, steps, seeds, refs=()):
    return lambda: build("multi_hop_3", tpl, phr(), anchor, steps, seeds, refs)


def ag(tpl, phr, anchor, steps, seeds, refs=()):
    return lambda: build("aggregation", tpl, phr(), anchor, steps, seeds, refs)


def un(tpl, phr, anchor, steps, seeds, refs, premise):
    return lambda: build("unanswerable", tpl, phr(), anchor, steps, seeds, refs, premise=premise)


def make_pools():
    """Build candidate factories for every template. Surface-form RNG is consumed only when a factory runs."""
    SKILLS = unique_skills()
    INC_PROJECTS = {i["project"] for i in W["incidents"]}
    S, M2, M3, AG, UN = {}, {}, {}, {}, {}

    # single hop ------------------------------------------------------------------------------
    S["sh_manager"] = [lambda x=x: build("single_hop", "sh_manager", [
        f"Who is {name(x)}'s manager?", f"Who does {name(x)} report to?", f"Who manages {name(x)}?"],
        x, [("reports_to", "fwd")], [x]) for x in P if P[x]["manager"]]
    S["sh_team"] = [lambda x=x: build("single_hop", "sh_team", [
        f"Which team is {name(x)} on?", f"What team does {name(x)} work in?", f"{name(x)} is a member of which team?"],
        x, [("member_of", "fwd")], [x]) for x in P if has_team(x)]
    S["sh_expert"] = [lambda s=s: build("single_hop", "sh_expert", [
        f"Who is the go-to person for {s}?", f"Who at Corvane has expertise in {s}?", f"If I need help with {s}, who should I ask?"],
        s, [("has_skill", "rev")], [], refs=[s]) for s, h in SKILLS.items() if len(h) == 1]
    S["sh_proj_owner"] = [lambda x=x: (lambda p: build("single_hop", "sh_proj_owner", [
        f"Which team owns {p}?", f"What team is {p} owned by?", f"Which team is the owning team for {p}?"],
        x, [("owns_project", "fwd")], [x]))(surf(x)) for x in PR]
    S["sh_proj_lead"] = [lambda x=x: (lambda p: build("single_hop", "sh_proj_lead", [
        f"Who leads {p}?", f"Who is the lead for {p}?", f"Who is driving {p} as its project lead?"],
        x, [("leads_project", "fwd")], [x]))(surf(x)) for x in PR]
    S["sh_team_lead"] = [lambda x=x: (lambda t: build("single_hop", "sh_team_lead", [
        f"Who leads {t}?", f"Who is the team lead of {t}?", f"Who runs {t}?"],
        x, [("leads_team", "fwd")], [x]))(surf(x)) for x in T]
    S["sh_team_dept"] = [lambda x=x: build("single_hop", "sh_team_dept", [
        f"Which department is the {T[x]['short']} team in?", f"Which department does the {T[x]['short']} team roll up into?",
        f"The {T[x]['short']} team sits in which department?"], x, [("team_in_dept", "fwd")], [x]) for x in T]
    S["sh_dept_head"] = [lambda x=x: build("single_hop", "sh_dept_head", [
        f"Who heads {name(x)}?", f"Who is the head of the {name(x)} department?", f"Who runs the {name(x)} organization?"],
        x, [("heads_dept", "fwd")], [x]) for x in D]
    S["sh_inc_project"] = [lambda i=i: build("single_hop", "sh_inc_project", [
        f"Which project was affected by {i}?", f"What project did {i} hit?", f"{i} impacted which project?"],
        i, [("incident_project", "fwd")], [], refs=[i]) for i in INC]
    S["sh_inc_reporter"] = [lambda i=i: build("single_hop", "sh_inc_reporter", [
        f"Who reported {i}?", f"Who first flagged {i}?", f"Who opened incident {i}?"],
        i, [("incident_reporter", "fwd")], [], refs=[i]) for i in INC]
    S["sh_inc_resolver"] = [lambda i=i: build("single_hop", "sh_inc_resolver", [
        f"Who resolved {i}?", f"Who rolled out the fix for {i}?", f"Which person fixed incident {i}?"],
        i, [("incident_resolver", "fwd")], [], refs=[i]) for i in INC]
    S["sh_inc_cause"] = [lambda i=i: build("single_hop", "sh_inc_cause", [
        f"What was the root cause of {i}?", f"What was {i} traced to?", f"What did the postmortem find caused {i}?"],
        i, [("incident_cause", "fwd")], [], refs=[i]) for i in INC]
    S["sh_dec_by"] = [lambda d=d: build("single_hop", "sh_dec_by", [
        f"Who made the call to {action(d)}?", f"Who decided to {action(d)}?", f"Who signed off on the plan to {action(d)}?"],
        d, [("decision_by", "fwd")], [DEC[d]["project"]], refs=[action(d)]) for d in DEC]
    S["sh_dep"] = [lambda x=x: (lambda p: build("single_hop", "sh_dep", [
        f"Which project does {p} depend on?", f"What upstream project is {p} blocked on?", f"{p} builds on top of which project?"],
        x, [("depends_on", "fwd")], [x]))(surf(x)) for x in PR if len(PR[x]["depends_on"]) == 1]

    # multi hop, 2 ------------------------------------------------------------------------------
    for x in PR:
        M2.setdefault("m2_projlead_manager", []).append(m2("m2_projlead_manager", lambda x=x: (lambda p: [
            f"Who manages the lead of {p}?", f"Who does the {name(x)} lead report to?", f"Who is the manager of the person leading {p}?"])(surf(x)),
            x, [("leads_project", "fwd"), ("reports_to", "fwd")], [x]))
        M2.setdefault("m2_owner_lead", []).append(m2("m2_owner_lead", lambda x=x: (lambda p: [
            f"Who leads the team that owns {p}?", f"Who is the team lead of the team responsible for {p}?",
            f"Who runs the team that {p} belongs to?"])(surf(x)),
            x, [("owns_project", "fwd"), ("leads_team", "fwd")], [x]))
        M2.setdefault("m2_owner_dept", []).append(m2("m2_owner_dept", lambda x=x: (lambda p: [
            f"Which department is the team that owns {p} in?", f"In which department does the owning team of {p} sit?",
            f"{p} is owned by a team in which department?"])(surf(x)),
            x, [("owns_project", "fwd"), ("team_in_dept", "fwd")], [x]))
        if len(PR[x]["depends_on"]) == 1:
            M2.setdefault("m2_dep_lead", []).append(m2("m2_dep_lead", lambda x=x: (lambda p: [
                f"Who leads the project that {p} depends on?", f"Who is the lead of {p}'s upstream dependency?",
                f"{p} is blocked on another project; who leads that project?"])(surf(x)),
                x, [("depends_on", "fwd"), ("leads_project", "fwd")], [x]))
            M2.setdefault("m2_dep_owner", []).append(m2("m2_dep_owner", lambda x=x: (lambda p: [
                f"Which team owns the project that {p} depends on?", f"Which team is responsible for {p}'s upstream dependency?",
                f"{p} builds on another project; which team owns it?"])(surf(x)),
                x, [("depends_on", "fwd"), ("owns_project", "fwd")], [x]))
    for i in INC:
        M2.setdefault("m2_inc_lead", []).append(m2("m2_inc_lead", lambda i=i: [
            f"Who leads the project affected by {i}?", f"Who is the lead of the project that {i} hit?",
            f"{i} impacted a project; who leads it?"], i, [("incident_project", "fwd"), ("leads_project", "fwd")], [], [i]))
        M2.setdefault("m2_inc_owner", []).append(m2("m2_inc_owner", lambda i=i: [
            f"Which team owns the project affected by {i}?", f"Which team is responsible for the project that {i} hit?",
            f"{i} impacted a project; which team owns that project?"], i, [("incident_project", "fwd"), ("owns_project", "fwd")], [], [i]))
        if has_team(INC[i]["reported_by"]):
            M2.setdefault("m2_reporter_team", []).append(m2("m2_reporter_team", lambda i=i: [
                f"Which team is the person who reported {i} on?", f"What team does the reporter of {i} work in?",
                f"Whoever first flagged {i} belongs to which team?"], i, [("incident_reporter", "fwd"), ("member_of", "fwd")], [], [i]))
        M2.setdefault("m2_resolver_manager", []).append(m2("m2_resolver_manager", lambda i=i: [
            f"Who manages the person who resolved {i}?", f"Who does the engineer who fixed {i} report to?",
            f"Who is the manager of whoever rolled out the fix for {i}?"], i, [("incident_resolver", "fwd"), ("reports_to", "fwd")], [], [i]))
    for x in P:
        if has_team(x):
            M2.setdefault("m2_person_dept", []).append(m2("m2_person_dept", lambda x=x: [
                f"Which department does {name(x)}'s team belong to?", f"In which department is the team that {name(x)} works in?",
                f"{name(x)}'s team rolls up into which department?"], x, [("member_of", "fwd"), ("team_in_dept", "fwd")], [x]))
        m = P[x]["manager"]
        if m and P[m]["manager"]:
            M2.setdefault("m2_skip_manager", []).append(m2("m2_skip_manager", lambda x=x: [
                f"Who is {name(x)}'s skip-level manager?", f"Who manages {name(x)}'s manager?", f"Who does {name(x)}'s manager report to?"],
                x, [("reports_to", "fwd"), ("reports_to", "fwd")], [x]))
    for d in DEC:
        if has_team(DEC[d]["decided_by"]):
            M2.setdefault("m2_decider_team", []).append(m2("m2_decider_team", lambda d=d: [
                f"Which team is the person who decided to {action(d)} on?", f"What team does whoever made the call to {action(d)} work in?",
                f"The person who signed off on the plan to {action(d)} belongs to which team?"],
                d, [("decision_by", "fwd"), ("member_of", "fwd")], [DEC[d]["project"]], [action(d)]))
    for s, h in SKILLS.items():
        if len(h) == 1 and has_team(h[0]):
            M2.setdefault("m2_expert_team", []).append(m2("m2_expert_team", lambda s=s: [
                f"Which team is the go-to person for {s} on?", f"What team does Corvane's {s} expert work in?",
                f"The resident expert on {s} belongs to which team?"], s, [("has_skill", "rev"), ("member_of", "fwd")], [], [s]))

    # multi hop, 3 ------------------------------------------------------------------------------
    for i in INC:
        M3.setdefault("m3_inc_owner_dept", []).append(m3("m3_inc_owner_dept", lambda i=i: [
            f"Which department is the team that owns the project affected by {i} in?",
            f"{i} hit a project; in which department is the team that owns it?",
            f"The project impacted by {i} is owned by a team in which department?"],
            i, [("incident_project", "fwd"), ("owns_project", "fwd"), ("team_in_dept", "fwd")], [], [i]))
        M3.setdefault("m3_inc_owner_lead", []).append(m3("m3_inc_owner_lead", lambda i=i: [
            f"Who leads the team that owns the project affected by {i}?",
            f"{i} hit a project; who is the team lead of the team that owns it?",
            f"Who runs the team responsible for the project that {i} impacted?"],
            i, [("incident_project", "fwd"), ("owns_project", "fwd"), ("leads_team", "fwd")], [], [i]))
        M3.setdefault("m3_inc_lead_manager", []).append(m3("m3_inc_lead_manager", lambda i=i: [
            f"Who manages the lead of the project affected by {i}?",
            f"{i} hit a project; who does that project's lead report to?",
            f"Who is the manager of the person leading the project that {i} impacted?"],
            i, [("incident_project", "fwd"), ("leads_project", "fwd"), ("reports_to", "fwd")], [], [i]))
        if has_team(INC[i]["reported_by"]):
            M3.setdefault("m3_reporter_dept", []).append(m3("m3_reporter_dept", lambda i=i: [
                f"Which department is the team of the person who reported {i} in?",
                f"Whoever first flagged {i} is on a team in which department?",
                f"In which department does the team of {i}'s reporter sit?"],
                i, [("incident_reporter", "fwd"), ("member_of", "fwd"), ("team_in_dept", "fwd")], [], [i]))
    for x in PR:
        M3.setdefault("m3_projlead_skip", []).append(m3("m3_projlead_skip", lambda x=x: (lambda p: [
            f"Who is the skip-level manager of the person leading {p}?", f"Who manages the manager of the {name(x)} lead?",
            f"Who does the manager of {p}'s lead report to?"])(surf(x)),
            x, [("leads_project", "fwd"), ("reports_to", "fwd"), ("reports_to", "fwd")], [x]))
        M3.setdefault("m3_owner_dept_head", []).append(m3("m3_owner_dept_head", lambda x=x: (lambda p: [
            f"Who heads the department of the team that owns {p}?",
            f"{p} is owned by a team; who is the head of that team's department?",
            f"Who runs the department that {p}'s owning team sits in?"])(surf(x)),
            x, [("owns_project", "fwd"), ("team_in_dept", "fwd"), ("heads_dept", "fwd")], [x]))
        if len(PR[x]["depends_on"]) == 1:
            M3.setdefault("m3_dep_owner_lead", []).append(m3("m3_dep_owner_lead", lambda x=x: (lambda p: [
                f"Who leads the team that owns the project {p} depends on?",
                f"{p} is blocked on another project; who leads the team that owns it?",
                f"Who is the team lead responsible for {p}'s upstream dependency?"])(surf(x)),
                x, [("depends_on", "fwd"), ("owns_project", "fwd"), ("leads_team", "fwd")], [x]))
            M3.setdefault("m3_dep_lead_manager", []).append(m3("m3_dep_lead_manager", lambda x=x: (lambda p: [
                f"Who manages the lead of the project that {p} depends on?",
                f"{p} builds on another project; who does that project's lead report to?",
                f"Who is the manager of the person leading {p}'s upstream dependency?"])(surf(x)),
                x, [("depends_on", "fwd"), ("leads_project", "fwd"), ("reports_to", "fwd")], [x]))
    for d in DEC:
        if has_team(DEC[d]["decided_by"]):
            M3.setdefault("m3_decider_dept", []).append(m3("m3_decider_dept", lambda d=d: [
                f"Which department is the team of the person who decided to {action(d)} in?",
                f"Whoever made the call to {action(d)} is on a team in which department?",
                f"In which department does the team of the person who signed off on the plan to {action(d)} sit?"],
                d, [("decision_by", "fwd"), ("member_of", "fwd"), ("team_in_dept", "fwd")], [DEC[d]["project"]], [action(d)]))
    for s, h in SKILLS.items():
        if len(h) == 1 and has_team(h[0]):
            M3.setdefault("m3_expert_dept", []).append(m3("m3_expert_dept", lambda s=s: [
                f"Which department is the team of the go-to person for {s} in?",
                f"Corvane's {s} expert is on a team in which department?",
                f"In which department does the team of the resident expert on {s} sit?"],
                s, [("has_skill", "rev"), ("member_of", "fwd"), ("team_in_dept", "fwd")], [], [s]))

    # aggregation ------------------------------------------------------------------------------
    for x in T:
        AG.setdefault("ag_team_members", []).append(ag("ag_team_members", lambda x=x: (lambda t: [
            f"Who is on {t}?", f"List the members of {t}.", f"Which people belong to {t}?"])(surf(x)), x, [("member_of", "rev")], [x]))
        AG.setdefault("ag_team_projects", []).append(ag("ag_team_projects", lambda x=x: (lambda t: [
            f"Which projects does {t} own?", f"What projects are owned by {t}?", f"List the projects {t} is the owning team for."])(surf(x)),
            x, [("owns_project", "rev")], [x]))
    for x in PR:
        AG.setdefault("ag_proj_members", []).append(ag("ag_proj_members", lambda x=x: (lambda p: [
            f"Besides its lead, who works on {p}?", f"Who is staffed on {p}, not counting the project lead?",
            f"Other than the lead, which people contribute to {p}?"])(surf(x)), x, [("project_member", "fwd")], [x]))
        AG.setdefault("ag_owner_members", []).append(ag("ag_owner_members", lambda x=x: (lambda p: [
            f"Who is on the team that owns {p}?", f"List the members of the team responsible for {p}.",
            f"Which people belong to {p}'s owning team?"])(surf(x)), x, [("owns_project", "fwd"), ("member_of", "rev")], [x]))
        AG.setdefault("ag_dependents", []).append(ag("ag_dependents", lambda x=x: (lambda p: [
            f"Which projects depend on {p}?", f"What projects are blocked when {p} slips?", f"List the projects that build on top of {p}."])(surf(x)),
            x, [("depends_on", "rev")], [x]))
        AG.setdefault("ag_dependencies", []).append(ag("ag_dependencies", lambda x=x: (lambda p: [
            f"Which projects does {p} depend on?", f"What are the upstream dependencies of {p}?", f"List the projects {p} builds on."])(surf(x)),
            x, [("depends_on", "fwd")], [x]))
        AG.setdefault("ag_proj_incidents", []).append(ag("ag_proj_incidents", lambda x=x: (lambda p: [
            f"Which incidents affected {p}?", f"List the incidents that hit {p}.", f"What incidents has {p} had?"])(surf(x)),
            x, [("incident_project", "rev")], [x]))
        AG.setdefault("ag_inc_reporters", []).append(ag("ag_inc_reporters", lambda x=x: (lambda p: [
            f"Who reported incidents affecting {p}?", f"Which people flagged incidents that hit {p}?",
            f"List everyone who opened an incident on {p}."])(surf(x)), x, [("incident_project", "rev"), ("incident_reporter", "fwd")], [x]))
        AG.setdefault("ag_inc_resolvers", []).append(ag("ag_inc_resolvers", lambda x=x: (lambda p: [
            f"Who resolved incidents affecting {p}?", f"Which people fixed incidents that hit {p}?",
            f"List everyone who rolled out a fix for an incident on {p}."])(surf(x)), x, [("incident_project", "rev"), ("incident_resolver", "fwd")], [x]))
    for x in P:
        AG.setdefault("ag_direct_reports", []).append(ag("ag_direct_reports", lambda x=x: [
            f"Who reports directly to {name(x)}?", f"Who are {name(x)}'s direct reports?", f"Which people does {name(x)} manage directly?"],
            x, [("reports_to", "rev")], [x]))
        AG.setdefault("ag_person_leads", []).append(ag("ag_person_leads", lambda x=x: [
            f"Which projects does {name(x)} lead?", f"What projects is {name(x)} the lead for?", f"List the projects {name(x)} is driving as lead."],
            x, [("leads_project", "rev")], [x]))
        AG.setdefault("ag_person_projects", []).append(ag("ag_person_projects", lambda x=x: [
            f"Which projects is {name(x)} contributing to as a team member?", f"What projects is {name(x)} staffed on, apart from any they lead?",
            f"List the projects {name(x)} works on as a contributor."], x, [("project_member", "rev")], [x]))
        AG.setdefault("ag_person_decisions", []).append(ag("ag_person_decisions", lambda x=x: [
            f"Which projects did {name(x)} make decisions about?", f"For which projects did {name(x)} make the final call on something?",
            f"List the projects where {name(x)} signed off on a decision."], x, [("decision_by", "rev"), ("decision_what", "fwd")], [x]))
    for x in D:
        AG.setdefault("ag_dept_teams", []).append(ag("ag_dept_teams", lambda x=x: [
            f"Which teams are in the {name(x)} department?", f"What teams roll up into the {name(x)} department?",
            f"List the teams that sit in the {name(x)} department."], x, [("team_in_dept", "rev")], [x]))
        AG.setdefault("ag_dept_projects", []).append(ag("ag_dept_projects", lambda x=x: [
            f"Which projects are owned by teams in the {name(x)} department?", f"What projects belong to teams of the {name(x)} department?",
            f"List the projects owned by any team in the {name(x)} department."], x, [("team_in_dept", "rev"), ("owns_project", "rev")], [x]))
    for s, h in SKILLS.items():
        AG.setdefault("ag_skill_people", []).append(ag("ag_skill_people", lambda s=s: [
            f"Who has expertise in {s}?", f"Which people can help with {s}?", f"List everyone with experience in {s}."],
            s, [("has_skill", "rev")], [], [s]))

    # unanswerable ------------------------------------------------------------------------------
    for x in PR:
        if x not in INC_PROJECTS:
            UN.setdefault("un_inc_reporter", []).append(un("un_inc_reporter", lambda x=x: (lambda p: [
                f"Who reported the incident that affected {p}?", f"Who first flagged the outage on {p}?", f"Who opened the incident ticket for {p}?"])(surf(x)),
                x, [("incident_project", "rev"), ("incident_reporter", "fwd")], [x], [], {"kind": "project_without_incident", "project": x}))
            UN.setdefault("un_inc_cause", []).append(un("un_inc_cause", lambda x=x: (lambda p: [
                f"What was the root cause of the incident on {p}?", f"What did the {name(x)} incident postmortem find?",
                f"What was the outage on {p} traced to?"])(surf(x)),
                x, [("incident_project", "rev"), ("incident_cause", "fwd")], [x], [], {"kind": "project_without_incident", "project": x}))
        if not PR[x]["depends_on"]:
            UN.setdefault("un_dep", []).append(un("un_dep", lambda x=x: (lambda p: [
                f"Which project does {p} depend on?", f"What upstream project is {p} blocked on?", f"{p} builds on top of which project?"])(surf(x)),
                x, [("depends_on", "fwd")], [x], [], {"kind": "project_dependency_none", "project": x}))
            UN.setdefault("un_dep_2hop", []).append(un("un_dep_2hop", lambda x=x: (lambda p: [
                f"Who leads the project that {p} depends on?", f"Who is the lead of {p}'s upstream dependency?",
                f"Who is the lead of the project {p} is blocked on?"])(surf(x)),
                x, [("depends_on", "fwd"), ("leads_project", "fwd")], [x], [], {"kind": "project_dependency_none_2hop", "project": x}))
    for x in P:
        if not has_team(x):
            phr = (lambda x=x: [f"Which team is {name(x)} on?", f"What team does {name(x)} work in?", f"{name(x)} is a member of which team?"])
            UN.setdefault("un_no_team", []).append(un("un_no_team", phr, x, [("member_of", "fwd")], [x], [], {"kind": "person_without_team", "person": x}))
        if not P[x]["manager"]:
            UN.setdefault("un_no_manager", []).append(un("un_no_manager", lambda x=x: [
                f"Who is {name(x)}'s manager?", f"Who does {name(x)} report to?", f"Who manages {name(x)}?"],
                x, [("reports_to", "fwd")], [x], [], {"kind": "person_without_manager", "person": x}))
    for i in ["INC-1043", "INC-1058", "INC-1071", "INC-1086", "INC-1100", "INC-1124"]:
        UN.setdefault("un_unknown_incident", []).append(un("un_unknown_incident", lambda i=i: [
            f"Who reported {i}?", f"Who first flagged {i}?", f"Who opened incident {i}?"],
            i, [("incident_reporter", "fwd")], [], [i], {"kind": "unknown_incident", "incident": i}))
    for s in ["Rust systems programming", "Salesforce administration", "GraphQL schema design", "Snowflake cost tuning",
              "machine learning model serving", "iOS push notifications", "localization", "data privacy law"]:
        UN.setdefault("un_unknown_skill", []).append(un("un_unknown_skill", lambda s=s: [
            f"Who is the go-to person for {s}?", f"Who at Corvane has expertise in {s}?", f"If I need help with {s}, who should I ask?"],
            s, [("has_skill", "rev")], [], [s], {"kind": "unknown_skill", "skill": s}))
    _swap = random.Random(SEED + 1)
    for d in sorted(DEC):
        alt = _swap.choice(sorted(p for p in PR if p != DEC[d]["project"]))
        a = DEC[d]["text"].format(P=PR[alt]["name"])
        UN.setdefault("un_decision_swap", []).append(un("un_decision_swap", lambda a=a: [
            f"Who made the call to {a}?", f"Who decided to {a}?", f"Who signed off on the plan to {a}?"],
            f"{d}->{alt}", [("decision_by", "fwd")], [alt], [a], {"kind": "decision_swap", "action_template": DEC[d]["text"], "project": alt}))

    return S, M2, M3, AG, UN


def sample(pools, n):
    """Round-robin over templates (shuffled pools) until n questions are built or pools run dry."""
    queues = {t: rng.sample(c, len(c)) for t, c in sorted(pools.items())}
    out = []
    while len(out) < n and any(queues.values()):
        for t in sorted(queues):
            while queues[t]:
                r = queues[t].pop()()
                if r:
                    out.append(r); break
            if len(out) == n:
                break
    return out


def main(argv=None):
    global DATA, OUT, questions
    args = parse_args(argv)
    DATA = (args.data or DEFAULT_DATA).resolve()
    OUT = (args.out or (DATA / "eval")).resolve()
    load_world(DATA)
    reset_state(args.seed)
    S, M2, M3, AG, UN = make_pools()
    for qtype, pools in [("single_hop", S), ("multi_hop_2", M2), ("multi_hop_3", M3), ("aggregation", AG), ("unanswerable", UN)]:
        got = sample(pools, TARGETS[qtype])
        prefix = {"single_hop": "sh", "multi_hop_2": "m2", "multi_hop_3": "m3", "aggregation": "ag", "unanswerable": "un"}[qtype]
        for k, r in enumerate(got, 1):
            r["id"] = f"orgqa-{prefix}-{k:03d}"
        questions.extend(got)
        print(f"{qtype:13s} {len(got):3d} / {TARGETS[qtype]}")
    OUT.joinpath("splits").mkdir(parents=True, exist_ok=True)
    dump = lambda path, rows: path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    dump(OUT / "questions.jsonl", questions)
    split_rng = random.Random(SEED)
    dev, test = [], []
    for qtype in TARGETS:
        rows = [r for r in questions if r["type"] == qtype]
        split_rng.shuffle(rows)
        k = round(DEV_SHARE * len(rows))
        dev += rows[:k]; test += rows[k:]
    dev.sort(key=lambda r: r["id"]); test.sort(key=lambda r: r["id"])
    dump(OUT / "splits/dev.jsonl", dev)
    dump(OUT / "splits/test.jsonl", test)
    print(f"seed {SEED}; data {DATA}; out {OUT}")
    print(f"total {len(questions)}; dev {len(dev)}; test {len(test)}")


if __name__ == "__main__":
    main()
