# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Render the OrgKB document corpus from the world model.

Outputs <out>/corpus/docs.jsonl (retrievable documents) and <out>/world/doc_facts.jsonl (evaluation-only:
which world facts each document states directly or indirectly, and which directory entities it names).
"""
import argparse
import datetime as dt
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]
P_INDIRECT = 0.25
POS = {"she": "her", "he": "his", "they": "their"}

# Filled by configure(); kept as module globals so the existing helpers stay unchanged.
SEED = DATA = rng = W = None
P = T = D = PR = MTG = DEC = INC = F = ENT = None
FT = BY_S = BY_O = VIA = CAP = None
used = Counter()
DOCS = []

TPL = {  # {s} subject, {o} object, {pos} subject's possessive pronoun, {sym} incident symptom
    "reports_to": ["{s} reports to {o}.", "{o} is {s}'s manager.", "{s} has a weekly 1:1 with {o}, {pos} manager.",
                   "{o}, who manages {s}, signed off on the plan.", "{s} now reports directly to {o}."],
    "member_of": ["{s} is part of {o}.", "{s} works in {o}.", "{s} joined {o} a while back and has been busy since.",
                  "{s} from {o} is covering on-call this week.", "Over in {o}, {s} has been heads-down on tooling."],
    "has_skill": ["{s} is our go-to person for {o}.", "If you need help with {o}, ask {s}.", "{s} has deep experience with {o}.",
                  "{s} ran an internal workshop on {o}.", "{s} is the resident expert on {o}."],
    "leads_team": ["{o} leads {s}.", "{s} is led by {o}.", "{o}, who runs {s}, will walk through the plan.",
                   "Questions for {s} should go to their lead, {o}.", "{o} is the team lead for {s}."],
    "team_in_dept": ["{s} sits in {o}.", "{o} includes {s}.", "{s} is one of the teams in {o}.", "{s} rolls up into {o}.",
                     "Org-wise, {s} is part of {o}."],
    "heads_dept": ["{o} heads {s}.", "{s} is run by {o}.", "{o}, head of {s}, opened the session.",
                   "{o} leads {s} and owns its budget.", "As head of {s}, {o} approved the plan."],
    "owns_project": ["{o} owns {s}.", "{s} is owned by {o}.", "{s} belongs to {o}.", "{o} is the owning team for {s}.",
                     "Roadmap and budget for {s} sit with {o}."],
    "leads_project": ["{o} is the lead for {s}.", "{s} is led by {o}.", "{o} is driving {s}.", "Point of contact for {s}: {o}.",
                      "{o} runs day-to-day work on {s} as its lead."],
    "project_member": ["{o} is contributing to {s}.", "{o} joined {s} this quarter.", "{o} has been working on {s}.",
                       "{o} is staffed on {s}.", "{o} picked up several tickets for {s}."],
    "depends_on": ["{s} depends on {o}.", "{s} is blocked until {o} ships its next milestone.", "{s} builds on top of {o}.",
                   "{o} is an upstream dependency for {s}.", "Any slip in {o} pushes {s} out as well."],
    "incident_project": ["{s} affected {o}.", "{o} was hit by {s}, which showed up as {sym}.", "{s} caused {sym} in {o}.",
                         "Impacted service for {s}: {o}."],
    "incident_reporter": ["{o} reported {s}.", "{s} was first flagged by {o}.", "{o} opened {s} after noticing {sym}.",
                          "Reported by: {o} ({s})."],
    "incident_resolver": ["{o} resolved {s}.", "{s} was fixed by {o}.", "{o} rolled out the fix for {s}.", "Resolved by: {o} ({s})."],
    "incident_cause": ["Root cause of {s}: {o}.", "{s} was traced to {o}.", "The underlying problem behind {s} turned out to be {o}.",
                       "Postmortem finding for {s}: {o}."],
    "decision_what": ["The group agreed to {a}.", "Decision: {a}.", "We decided to {a}.", "It was agreed that we will {a}.",
                      "Outcome: the plan now is to {a}."],
    "decision_by": ["{p} made the call to {a}.", "{p} decided to {a}.", "Final call from {p}: {a}.",
                    "{p} approved the proposal to {a}.", "After some debate, {p} signed off on the plan to {a}."],
    "decision_meeting": [" This was agreed in the {m} on {dt}.", " (Decided at the {m}, {dt}.)", " It came out of the {m} held on {dt}.",
                         " Context: {m}, {dt}."],
}
DISTRACT = [  # co-mention entities without stating any world relation
    "{p} and {q} will both be out next Friday.", "Thanks to {p} for organizing the book club this month.",
    "{p} asked whether the {P} slides can be reused for the all-hands.", "The {P} demo has moved to Thursday afternoon.",
    "{p} shared photos from the volunteering day.", "Reminder: {p} is collecting signups for the charity run.",
    "Congrats to {p} on {pos} work anniversary!", "{p} mentioned {P} during the coffee chat, nothing actionable yet.",
    "{p} attended the {P} demo and had a few questions.", "Notes from the {P} retro are in the shared drive.",
    "{T} will host the next lunch-and-learn.", "{p} and {q} are debating the best ramen spot near the office.",
    "The {D} town hall recording is now available.", "{p} asked how {T} handles access requests.",
]
FILLER = {
    "any": ["Let me know if anything here looks off.", "I'll keep this updated as things change.", "More details to follow once we have them.",
            "Happy to set up a call if that is easier.", "Links to the relevant dashboards are in the usual place.",
            "Please flag any concerns before the end of the week.", "Nothing here is final yet, so feedback is welcome.",
            "We will revisit this at the next planning cycle.", "Thanks everyone for the quick turnaround.",
            "The previous notes are archived in the shared drive.", "As always, the goal is to keep things simple.",
            "There is no action needed from most people.", "Please keep comments in the doc rather than in email.",
            "We are still collecting numbers for the quarterly review.", "Overall the week was fairly quiet.",
            "The budget numbers will be confirmed after finance closes the month.", "A short summary will go out in the weekly digest.",
            "Several people asked for clearer ownership of follow-ups, which is fair.", "The calendar invite has been updated with the new link.",
            "We are trying to reduce the number of recurring meetings this quarter.", "If you were not in the room, the recording is linked.",
            "Some of the open items are waiting on vendor responses.", "Please use the shared tracker so nothing falls through the cracks.",
            "The next checkpoint is at the end of the month.", "Hiring for open roles is still in progress.",
            "Feedback from the last survey has been folded into the plan.", "A few dates may shift slightly as dependencies firm up."],
    "email": ["Sorry for the slow reply, it has been a busy week.", "Looping in a couple of folks for visibility.",
              "Apologies if you already saw this in chat.", "Let me know what works for your calendar."],
    "chat_post": ["Good to know, thanks!", "Bookmarking this.", "Can someone pin this?", "Nice, that helps a lot."],
    "meeting_notes": ["Discussion ran over time, so remaining items move to next week.", "Open question on timelines, to be resolved async.",
                      "Brief round of updates, nothing blocking.", "Agreed to keep the meeting at 30 minutes going forward."],
    "status_report": ["Velocity was in line with the last sprint.", "No new risks were raised this week.", "Test coverage held steady.",
                      "A few small bugs were closed out.", "Documentation updates are in progress."],
    "incident_report": ["Customer impact was limited to a subset of accounts.", "Monitoring alerts fired within a few minutes.",
                        "A status page update was posted during the incident.", "Follow-up tickets have been filed for the remaining work.",
                        "No data loss was observed."],
    "wiki_page": ["This page is reviewed quarterly.", "See the onboarding checklist for access requests.",
                  "Older versions of this page are available in the history tab.", "Edits are welcome; please keep the format consistent.",
                  "Meeting cadence and rituals are listed in the team handbook."],
    "announcement": ["More details will be shared at the next all-hands.", "Questions can go in the usual feedback form.",
                     "Thank you all for the hard work this quarter.", "Please reach out if you have questions."],
}

IND_OK = {"reports_to", "member_of", "leads_team", "leads_project", "project_member", "owns_project",
          "decision_by", "incident_reporter", "incident_resolver"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 13)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def configure(seed, data):
    """Load the world and seed the RNG. Call order matches the former module-level init."""
    global SEED, DATA, rng, W, P, T, D, PR, MTG, DEC, INC, F, ENT
    global FT, BY_S, BY_O, VIA, CAP, used, DOCS
    SEED, DATA = seed, data
    W = json.loads((DATA / "world" / "world.json").read_text())
    if W.get("seed") != seed:
        raise SystemExit(f"world seed {W.get('seed')} != --seed {seed}")
    rng = random.Random(seed)
    P = {p["id"]: p for p in W["people"]}
    T = {t["id"]: t for t in W["teams"]}
    D = {d["id"]: d for d in W["departments"]}
    PR = {p["id"]: p for p in W["projects"]}
    MTG = {m["id"]: m for m in W["meetings"]}
    DEC = {d["id"]: d for d in W["decisions"]}
    INC = {i["id"]: i for i in W["incidents"]}
    F = {f["id"]: f for f in W["facts"]}
    ENT = set(P) | set(T) | set(D) | set(PR)
    FT = {(f["type"], f["s"], f["o"]): f["id"] for f in W["facts"]}
    BY_S, BY_O = defaultdict(list), defaultdict(list)
    for f in W["facts"]:
        BY_S[f["s"]].append(f["id"]); BY_O[f["o"]].append(f["id"])
    VIA = defaultdict(list)  # entity -> [(fact id, indirect description pattern, other entity)]
    for f in W["facts"]:
        pat = {"leads_project": "the {x} lead", "leads_team": "the lead of {x}", "heads_dept": "the head of {x}",
               "reports_to": "{x}'s manager", "owns_project": "the team that owns {x}"}.get(f["type"])
        if pat:
            VIA[f["o"]].append((f["id"], pat, f["s"]))
    CAP = {fid: rng.choices([1, 2, 3, 4], [35, 30, 20, 15])[0] for fid in F}  # max direct mentions per fact
    used = Counter()
    DOCS = []


def avail(fid):
    return used[fid] < CAP[fid]


def fmt(iso):
    return dt.date.fromisoformat(iso).strftime("%B %-d")


def cap(s):
    return s[0].upper() + s[1:]


def rdate(lo="2026-01-05", hi="2026-09-30"):
    a, b = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    return (a + dt.timedelta(days=rng.randrange(max(1, (b - a).days)))).isoformat()


def near(iso, lo=0, hi=10):
    return (dt.date.fromisoformat(iso) + dt.timedelta(days=rng.randint(lo, hi))).isoformat()


class Doc:
    def __init__(self, typ, date, author, meeting=None):
        self.typ, self.date, self.author, self.meeting = typ, date, author, meeting
        self.facts, self.indirect, self.ments = [], [], set()

    def ref(self, eid, style=None):
        """Surface form for an entity; every call is recorded as a gold mention."""
        self.ments.add(eid)
        kind, r = eid.split("_")[0], rng.random()
        if kind == "per":
            p = P[eid]
            if style == "full" or (style is None and r < 0.45):
                return p["name"]
            return p["nickname"] if p["nickname"] and (style == "first" and r < 0.3 or r > 0.8) else p["first"]
        if kind == "team":
            t = T[eid]
            if style == "full":
                return t["name"]
            return rng.choices([t["name"], t["short"], f"the {t['short']} team", rng.choice(t["informal"])], [30, 25, 25, 20])[0]
        if kind == "dept":
            d = D[eid]
            return d["name"] if style == "full" or r < 0.6 else rng.choice(d["aliases"])
        name = PR[eid]["name"]
        return name if style == "full" or r < 0.6 else f"Project {name}" if r < 0.85 else f"the {name} project"

    def record(self, fid, via=None):
        if via:
            self.indirect.append(dict(fact=fid, via=[via]))
        elif fid not in self.facts:
            self.facts.append(fid); used[fid] += 1


def obj_ref(doc, fid, allow):
    f = F[fid]
    if allow and f["type"] in IND_OK and rng.random() < P_INDIRECT:
        opts = [v for v in VIA[f["o"]] if v[0] != fid and v[2] not in (f["s"], f["o"])]
        if opts:
            via, pat, other = rng.choice(opts)
            return pat.format(x=doc.ref(other, "full" if other.startswith("proj") else None)), via
    return (doc.ref(f["o"]) if f["o"] in ENT else f["o"]), None


def say_decision(doc, d, by, mtg, allow):
    dec = DEC[d]
    ids = {t: FT[(t, d, o)] for t, o in [("decision_what", dec["project"]), ("decision_by", dec["decided_by"]),
                                         ("decision_meeting", dec["meeting"])]}
    a = dec["text"].format(P=doc.ref(dec["project"]))
    if by:
        who, via = obj_ref(doc, ids["decision_by"], allow)
        s = rng.choice(TPL["decision_by"]).format(p=who, a=a)
        doc.record(ids["decision_by"], via)
    else:
        s = rng.choice(TPL["decision_what"]).format(a=a)
    doc.record(ids["decision_what"])
    if doc.meeting == dec["meeting"]:
        doc.record(ids["decision_meeting"])
    elif mtg:
        m = MTG[dec["meeting"]]
        doc.ments.update(m["title_entities"])
        s += rng.choice(TPL["decision_meeting"]).format(m=m["title"], dt=fmt(m["date"]))
        doc.record(ids["decision_meeting"])
    return cap(s)


def say(doc, fid, allow=True):
    f = F[fid]
    if f["type"].startswith("decision_"):
        return say_decision(doc, f["s"], f["type"] == "decision_by", f["type"] == "decision_meeting", allow)
    o, via = obj_ref(doc, fid, allow)
    s = doc.ref(f["s"]) if f["s"] in ENT else f["s"]
    pos = POS[P[f["s"]]["pronoun"]] if f["s"] in P else "its"
    sym = INC[f["s"]]["symptom"] if f["s"] in INC else ""
    doc.record(fid, via)
    return cap(rng.choice(TPL[f["type"]]).format(s=s, o=o, pos=pos, sym=sym))


def distract(doc, projects=(), teams=()):
    p, q = rng.sample(list(P), 2)
    proj = rng.choice(list(projects) or list(PR))
    team = rng.choice(list(teams) or list(T))
    tpl = rng.choice(DISTRACT)
    vals = dict(pos=POS[P[p]["pronoun"]])
    for key, eid in [("p", p), ("q", q), ("P", proj), ("T", team), ("D", rng.choice(list(D)))]:
        if "{" + key + "}" in tpl:
            vals[key] = doc.ref(eid)
    return cap(tpl.format(**vals))


# ---------- document frames: header/footer refs are drawn once; body padding happens afterwards ----------
def f_email(doc, to):
    to = [x for x in to if x != doc.author] or others(1, [doc.author])
    hdr = f"From: {doc.ref(doc.author, 'full')}\nTo: {', '.join(doc.ref(x, 'full') for x in to)}\nSubject: {doc.title}\n\n"
    greet = rng.choice(["Hi {},", "Hey {},", "Hello {},"]).format(doc.ref(to[0], "first")) if len(to) == 1 else \
        rng.choice(["Hi all,", "Hi team,", "Hello everyone,"])
    sign = rng.choice(["Thanks,", "Best,", "Cheers,", "Regards,"]) + "\n" + doc.ref(doc.author, "first")
    return lambda body: f"{hdr}{greet}\n\n{' '.join(body)}\n\n{sign}"


def f_chat(doc, n_replies):
    ch = rng.choice(["general", "eng-chat", "random", "ask-anything", "kudos", "project-updates", "watercooler"])
    names = [doc.ref(doc.author)] + [doc.ref(x) for x in rng.sample([p for p in P if p != doc.author], n_replies)]
    def render(body):
        k = max(1, len(body) // 2)
        lines = [f"#{ch}", f"{names[0]}: {' '.join(body[:k])}"]
        lines += [f"  > {names[1 + i % n_replies]}: {s}" for i, s in enumerate(body[k:])]
        return "\n".join(lines)
    return render


def f_meeting(doc, attendees):
    hdr = f"Meeting: {doc.title}\nDate: {doc.date}\nAttendees: {', '.join(doc.ref(a) for a in attendees)}\n\nNotes:\n"
    owner = doc.ref(rng.choice(attendees))
    task = rng.choice(["circulate the notes", "update the tracker", "book a follow-up", "draft the summary for leadership"])
    return lambda body: hdr + "\n".join(f"- {s}" for s in body) + f"\n\nAction items:\n- {owner} to {task}."


def f_status(doc, proj):
    hdr = (f"Status report: {doc.ref(proj)} (week of {doc.date})\nOverall: {rng.choice(['green', 'green', 'amber', 'red'])}\n"
           + (f"Prepared by: {doc.ref(doc.author)}\n" if rng.random() < 0.5 else "") + "\nUpdates:\n")
    nxt = rng.choice(["finish the current milestone", "close out open review comments", "prepare the demo", "run the load test"])
    return lambda body: hdr + "\n".join(f"- {s}" for s in body) + f"\n\nNext steps: {nxt}."


def f_incident(doc, inc, state):
    i = INC[inc]
    hdr = f"Incident {inc} | {i['severity']} | {state}\nOpened: {i['date']}\n\nSummary: Users saw {i['symptom']}.\n\n"
    return lambda body: hdr + " ".join(body)


def f_wiki(doc):
    return lambda body: " ".join(body[:3]) + ("\n\n" + " ".join(body[3:]) if body[3:] else "")


def f_announce(doc):
    sig = doc.ref(doc.author, "full")
    return lambda body: " ".join(body) + f"\n\n- {sig}"


def emit(typ, author, date, title, facts, frame, intro=(), n_dist=None, hints=(), force=False, meeting=None):
    """title/intro items/frame are callables taking the Doc so that every entity reference is recorded."""
    doc = Doc(typ, date, author, meeting)
    doc.title = title(doc)
    body = [s(doc) for s in intro]
    order = {"decision_by": 0, "decision_meeting": 1}
    for fid in sorted(facts, key=lambda x: order.get(F[x]["type"], 2)):
        if fid not in doc.facts:
            body.append(say(doc, fid, allow=not force))
    projs = [h for h in hints if h.startswith("proj")]
    teams = [h for h in hints if h.startswith("team")]
    for _ in range(rng.choice([0, 1, 1, 2]) if n_dist is None else n_dist):
        body.insert(rng.randrange(len(intro), len(body) + 1), distract(doc, projs, teams))
    render = frame(doc)
    pool = rng.sample(FILLER[typ] + FILLER["any"], len(FILLER[typ] + FILLER["any"]))
    target = rng.randint(60, 120)
    while len(render(body).split()) < target:
        body.append(pool.pop() if pool and rng.random() < 0.8 else distract(doc, projs, teams))
    doc.text = render(body).replace("the the ", "the ").replace("The the ", "The ")
    doc.title = doc.title.replace("the the ", "the ")
    DOCS.append(doc)


def take(pool, k):
    c = [f for f in dict.fromkeys(pool) if avail(f)]
    rng.shuffle(c)
    return c[:k]


def person_pool(p):
    return [f for f in BY_S[p] if F[f]["type"] in ("reports_to", "member_of", "has_skill")]


def team_pool(t):
    return BY_S[t] + [f for f in BY_O[t] if F[f]["type"] in ("member_of", "owns_project")]


def proj_pool(p):
    return BY_S[p] + [f for f in BY_O[p] if F[f]["type"] == "depends_on"]


def proj_events(p):
    decs = [FT[(t, d["id"], d[k])] for d in W["decisions"] if d["project"] == p
            for t, k in [("decision_what", "project"), ("decision_by", "decided_by")]]
    return decs + [FT[("incident_project", i["id"], p)] for i in W["incidents"] if i["project"] == p]


def others(n, exclude=()):
    return rng.sample([p for p in P if p not in exclude], n)


# ---------- document kinds ----------
def wiki_team(t):
    emit("wiki_page", rng.choice(T[t]["members"]), rdate(), lambda d: f"{d.ref(t, 'full')} team page", take(team_pool(t), 5), f_wiki,
         intro=[lambda d: f"This page describes {d.ref(t)}, which focuses on {T[t]['focus']}."], hints=[t])


def wiki_project(p):
    emit("wiki_page", PR[p]["lead"], rdate(), lambda d: f"{d.ref(p, 'full')} project overview", take(proj_pool(p), 5), f_wiki,
         intro=[lambda d: f"{cap(d.ref(p))} is {PR[p]['description']}."], hints=[p])


def wiki_dept(dep):
    pool = BY_S[dep] + [f for f in BY_O[dep] if F[f]["type"] == "team_in_dept"]
    emit("wiki_page", D[dep]["head"], rdate(), lambda d: f"{d.ref(dep, 'full')} overview", take(pool, 4), f_wiki, n_dist=0)


def wiki_person(p):
    emit("wiki_page", p, rdate(), lambda d: f"Profile: {d.ref(p, 'full')}", take(person_pool(p), 4), f_wiki,
         intro=[lambda d: f"{d.ref(p)} is based in the {rng.choice(['Austin', 'Toronto', 'Lisbon', 'Nairobi', 'remote'])} office."])


def ann_joiner(p):
    author = P[p]["manager"] or p
    emit("announcement", author, rdate(), lambda d: f"Please welcome {d.ref(p, 'first')}", take(person_pool(p), 3), f_announce,
         intro=[lambda d: f"I'm happy to share that {d.ref(p, 'full')} is settling in well."], n_dist=0)


def ann_kickoff(p):
    emit("announcement", PR[p]["lead"], rdate(), lambda d: f"Kicking off {d.ref(p, 'full')}", take(proj_pool(p), 3), f_announce,
         intro=[lambda d: f"Today we are officially kicking off {d.ref(p)}, {PR[p]['description']}."], n_dist=0)


def ann_org(t):
    dep = D[T[t]["department"]]
    emit("announcement", dep["head"], rdate(), lambda d: f"Org update for {d.ref(t, 'full')}", take(BY_S[t] + BY_S[dep["id"]], 3), f_announce)


def ann_decision(dec):
    d = DEC[dec]
    emit("announcement", d["decided_by"], near(d["date"], 1, 5), lambda x: f"Update on {x.ref(d['project'], 'full')}",
         [FT[("decision_by", dec, d["decided_by"])]] if rng.random() < 0.5 else [FT[("decision_what", dec, d["project"])]], f_announce)


def ann_incident(inc):
    i = INC[inc]
    pool = [f for f in BY_S[inc] if F[f]["type"] in ("incident_project", "incident_resolver")]
    emit("announcement", i["resolved_by"], near(i["date"], 1, 4), lambda d: f"Resolved: {inc}", take(pool, 2), f_announce)


def ann_social(_):
    emit("announcement", rng.choice(list(P)), rdate(), lambda d: rng.choice(["Office closure next Monday", "Summer offsite plans",
         "Volunteering day signups", "New coffee machine"]), [], f_announce, n_dist=2)


def mtg_decision(m):
    mt = MTG[m]
    decs = [d for d in W["decisions"] if d["meeting"] == m]
    facts = [FT[("decision_by", d["id"], d["decided_by"])] if rng.random() < 0.7 else FT[("decision_what", d["id"], d["project"])]
             for d in decs]
    def title(doc):
        doc.ments.update(mt["title_entities"]); return mt["title"]
    emit("meeting_notes", mt["attendees"][0], mt["date"], title, facts, lambda d: f_meeting(d, mt["attendees"][:8]),
         hints=[d["project"] for d in decs], meeting=m, n_dist=rng.choice([0, 1]))


def mtg_sync(t):
    team = T[t]
    owned = [p for p in PR if PR[p]["owner_team"] == t]
    pool = [f for f in team_pool(t) if F[f]["type"] == "member_of"] + [f for p in owned for f in proj_pool(p)]
    emit("meeting_notes", team["lead"], rdate(), lambda d: f"{d.ref(t, 'full')} sync", take(pool, 3),
         lambda d: f_meeting(d, rng.sample(team["members"], 5)), hints=owned + [t])


def inc_initial(inc):
    i = INC[inc]
    pool = [f for f in BY_S[inc] if F[f]["type"] in ("incident_project", "incident_reporter")]
    emit("incident_report", i["reported_by"], i["date"], lambda d: f"{inc}: {i['symptom']}", take(pool, 2),
         lambda d: f_incident(d, inc, "Investigating"), n_dist=0)


def inc_postmortem(inc):
    i = INC[inc]
    pool = [f for f in BY_S[inc] if F[f]["type"] in ("incident_cause", "incident_resolver", "incident_project")]
    emit("incident_report", i["resolved_by"], near(i["date"], 2, 9), lambda d: f"Postmortem: {inc}", take(pool, 3),
         lambda d: f_incident(d, inc, "Resolved"), n_dist=0)


def status(p):
    emit("status_report", PR[p]["lead"], rdate(), lambda d: f"{d.ref(p, 'full')} weekly status",
         take(proj_pool(p) + proj_events(p), rng.choice([0, 1, 2, 3, 3])), lambda d: f_status(d, p), hints=[p])


def email_decision(dec):
    d, mt = DEC[dec], MTG[DEC[dec]["meeting"]]
    pool = [FT[(t, dec, d[k])] for t, k in [("decision_by", "decided_by"), ("decision_meeting", "meeting"), ("decision_what", "project")]]
    emit("email", rng.choice(mt["attendees"]), near(d["date"], 0, 6), lambda x: f"Follow-up: {x.ref(d['project'], 'full')}",
         take(pool, 1), lambda x: f_email(x, rng.sample(mt["attendees"], min(3, len(mt["attendees"])))), hints=[d["project"]])


def email_project(p):
    pool = proj_pool(p)
    to = rng.sample(PR[p]["members"], rng.choice([1, 2]))
    emit("email", rng.choice(list(P)), rdate(), lambda d: rng.choice(["Question about {}", "Staffing for {}", "Timeline check: {}"]).format(
        d.ref(p, "full")), take(pool, 3), lambda d: f_email(d, to), hints=[p])


def email_person(p):
    other = others(1, [p])[0]
    emit("email", other, rdate(), lambda d: rng.choice(["Intro", "Quick question", "Connecting you two", "Re: help needed"]),
         take(person_pool(p), 3), lambda d: f_email(d, [p] if rng.random() < 0.5 else others(2, [other])))


def email_logistics(_):
    emit("email", rng.choice(list(P)), rdate(), lambda d: rng.choice(["Room booking", "Reminder: expense reports", "Offsite logistics",
         "Calendar cleanup"]), [], lambda d: f_email(d, others(2)), n_dist=2)


def chat_skill(p):
    skills = [f for f in person_pool(p) if F[f]["type"] == "has_skill"]
    answer = take(skills, 1)  # may be empty: an unanswered question
    sk = F[(answer or [rng.choice(skills)])[0]]["o"]
    emit("chat_post", others(1, [p])[0], rdate(), lambda d: f"Question about {sk}", answer, lambda d: f_chat(d, 2),
         intro=[lambda d: f"Does anyone know who can help with {sk}?"], n_dist=rng.choice([0, 1]))


def chat_incident(inc):
    i = INC[inc]
    emit("chat_post", rng.choice(list(P)), near(i["date"], 0, 2), lambda d: f"Chatter about {inc}", take(BY_S[inc], 2),
         lambda d: f_chat(d, 2), intro=[lambda d: f"Anyone else seeing {i['symptom']}?"])


def chat_project(p):
    emit("chat_post", rng.choice(list(P)), rdate(), lambda d: f"Thread about {d.ref(p, 'full')}",
         take(proj_pool(p) + proj_events(p), rng.choice([0, 1, 2, 3])), lambda d: f_chat(d, rng.choice([1, 2, 3])), hints=[p])


def chat_team(t):
    emit("chat_post", rng.choice(T[t]["members"]), rdate(), lambda d: f"Hello from {d.ref(t, 'full')}", take(team_pool(t), 3),
         lambda d: f_chat(d, 2), hints=[t])


def chat_social(_):
    emit("chat_post", rng.choice(list(P)), rdate(), lambda d: rng.choice(["Weekend plans", "Lunch spots", "Book club", "Pet photos"]),
         [], lambda d: f_chat(d, rng.choice([1, 2, 3])), n_dist=rng.choice([1, 2, 3]))


COVER = {  # dedicated document for a fact that no planned document expressed
    "person": lambda f: emit(rng.choice(["chat_post", "email"]), others(1, [f["s"]])[0], rdate(), lambda d: "Quick note",
                             [f["id"]], lambda d: f_chat(d, 1) if d.typ == "chat_post" else f_email(d, [f["s"]]), force=True),
    "org": lambda f: emit("wiki_page", rng.choice(list(P)), rdate(), lambda d: "Org notes", [f["id"]], f_wiki, force=True),
    "project": lambda f: emit("status_report", PR[f["s"]]["lead"], rdate(), lambda d: f"{d.ref(f['s'], 'full')} weekly status",
                              [f["id"]], lambda d: f_status(d, f["s"]), force=True),
    "decision": lambda f: emit("email", DEC[f["s"]]["decided_by"], near(DEC[f["s"]]["date"], 0, 6), lambda d: "Recap",
                               [f["id"]], lambda d: f_email(d, others(2)), force=True),
    "incident": lambda f: emit("incident_report", INC[f["s"]]["resolved_by"], near(INC[f["s"]]["date"], 1, 9),
                               lambda d: f"Update: {f['s']}", [f["id"]], lambda d: f_incident(d, f["s"], "Monitoring"), force=True),
}


def cover_kind(f):
    if f["s"] in P:
        return "person"
    if f["s"] in PR:
        return "project"
    return {"dec": "decision", "INC": "incident"}.get(f["s"].split("_")[0].split("-")[0], "org")


def main(argv=None):
    args = parse_args(argv)
    configure(args.seed, args.out.resolve())
    plan = ([(wiki_team, t) for t in T] + [(wiki_project, p) for p in PR] + [(wiki_dept, d) for d in D]
            + [(wiki_person, p) for p in rng.sample(list(P), 24)] + [(ann_joiner, p) for p in rng.sample(list(P), 12)]
            + [(ann_kickoff, p) for p in rng.sample(list(PR), 8)] + [(ann_org, t) for t in rng.sample(list(T), 5)]
            + [(ann_decision, d) for d in rng.sample(list(DEC), 6)] + [(ann_incident, i) for i in rng.sample(list(INC), 4)]
            + [(ann_social, None)] * 6 + [(mtg_decision, m) for m in MTG] + [(mtg_sync, t) for t in T for _ in range(2)]
            + [(inc_initial, i) for i in INC] + [(inc_postmortem, i) for i in INC] + [(status, p) for p in PR for _ in range(5)]
            + [(email_decision, d) for d in DEC] + [(email_project, p) for p in PR for _ in range(2)]
            + [(email_person, p) for p in rng.sample(list(P), 40)] + [(email_logistics, None)] * 20
            + [(chat_skill, p) for p in rng.sample(list(P), 30)] + [(chat_incident, i) for i in INC]
            + [(chat_project, p) for p in PR for _ in range(2)] + [(chat_team, t) for t in T]
            + [(chat_social, None)] * 25)
    rng.shuffle(plan)
    for fn, arg in plan:
        fn(arg)
    for fid in F:
        if used[fid] == 0:
            COVER[cover_kind(F[fid])](F[fid])

    DOCS.sort(key=lambda d: (d.date, d.typ, d.title))
    docs_out = DATA / "corpus" / "docs.jsonl"
    facts_out = DATA / "world" / "doc_facts.jsonl"
    docs_out.parent.mkdir(parents=True, exist_ok=True)
    with docs_out.open("w") as fd, facts_out.open("w") as ff:
        for n, d in enumerate(DOCS, 1):
            did = f"doc_{n:04d}"
            fd.write(json.dumps(dict(id=did, type=d.typ, title=d.title, text=d.text, date=d.date, author=P[d.author]["name"],
                                     source="synthetic-orgkb", created_by="template-generator-v1"), ensure_ascii=False) + "\n")
            ff.write(json.dumps(dict(doc_id=did, facts=d.facts, indirect=d.indirect, entities=sorted(d.ments))) + "\n")
    print(f"corpus: {len(DOCS)} docs {dict(Counter(d.typ for d in DOCS))} -> {docs_out}")


if __name__ == "__main__":
    main()
