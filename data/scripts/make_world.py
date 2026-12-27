# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Generate the OrgKB ground-truth world (fictional company) -> <out>/world/world.json.

The world is evaluation-only ground truth. Retrieval and graph-construction code must never read it.
"""
import argparse
import datetime as dt
import json
import random
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]

# (first name, pronoun, nickname). Unique first names; none are common English words.
NAMES = [
    ("Amara", "she", None), ("Tomasz", "he", "Tomek"), ("Priya", "she", None), ("Kwame", "he", None),
    ("Ingrid", "she", None), ("Mateo", "he", None), ("Yuki", "she", None), ("Farah", "she", None),
    ("Dmitri", "he", "Dima"), ("Leilani", "she", None), ("Oluwaseun", "he", "Seun"), ("Siobhan", "she", None),
    ("Rafael", "he", "Rafa"), ("Anjali", "she", None), ("Bogdan", "he", None), ("Thandiwe", "she", "Thandi"),
    ("Kenji", "he", None), ("Marisol", "she", None), ("Elif", "she", None), ("Tariq", "he", None),
    ("Nadia", "she", None), ("Joaquin", "he", None), ("Saoirse", "she", None), ("Hamid", "he", None),
    ("Ximena", "she", None), ("Aleksander", "he", "Alek"), ("Chiara", "she", None), ("Obinna", "he", None),
    ("Meilin", "she", None), ("Linnea", "she", None), ("Ravi", "he", None), ("Zainab", "she", None),
    ("Henrik", "he", None), ("Catalina", "she", "Cata"), ("Emeka", "he", None), ("Sunita", "she", None),
    ("Lorenzo", "he", "Enzo"), ("Ayesha", "she", None), ("Mikael", "he", None), ("Valentina", "she", "Vale"),
    ("Kofi", "he", None), ("Hyejin", "she", None), ("Desmond", "he", "Dez"), ("Fatima", "she", None),
    ("Arjun", "he", None), ("Roisin", "she", None), ("Malik", "he", None), ("Svetlana", "she", "Sveta"),
    ("Ignacio", "he", "Nacho"), ("Keiko", "she", None), ("Babajide", "he", "Jide"), ("Annika", "she", None),
    ("Nikhil", "he", "Nik"), ("Lucia", "she", None), ("Tendai", "they", None), ("Wilhelmina", "she", "Mina"),
    ("Jaewon", "he", None), ("Paulo", "he", None), ("Imani", "she", None), ("Soren", "he", None),
    ("Kai", "they", None), ("Alexis", "they", None), ("Beatriz", "she", None), ("Haruto", "he", None),
]
LAST = [
    "Okafor", "Kowalski", "Raman", "Mensah", "Lindqvist", "Herrera", "Tanaka", "Haddad", "Volkov", "Kahale",
    "Adeyemi", "Byrne", "Duarte", "Mehta", "Popescu", "Ndlovu", "Watanabe", "Castillo", "Yilmaz", "Rahimi",
    "Benali", "Ortega", "Gallagher", "Karimi", "Villanueva", "Nowak", "Ricci", "Eze", "Zhang", "Bergstrom",
    "Iyer", "Bello", "Sorensen", "Morales", "Obi", "Pillai", "Esposito", "Siddiqui", "Laine", "Moretti",
    "Asante", "Park", "Doyle", "Hussain", "Kapoor", "Mahlangu", "Petrova", "Fuentes", "Mori", "Oyelaran",
    "Lund", "Bhatt", "Romero", "Chikwanha", "Vogel", "Amaral", "Oduya", "Sato", "Brennan", "Novak",
]

DEPTS = [  # id, name, directory aliases, teams
    ("dept_engineering", "Engineering", ["Eng", "the engineering org"], ["platform", "data", "mobile", "security"]),
    ("dept_product", "Product & Design", ["Product and Design", "P&D"], ["pm", "design"]),
    ("dept_operations", "Operations", ["Ops", "the operations org"], ["cs", "bizops"]),
]
TEAMS = {  # key: name, short (in directory), informal aliases (NOT in directory), focus, skills
    "platform": ("Platform Engineering", "Platform", ["the platform folks", "the infra crew"], "shared infrastructure",
                 ["Kubernetes", "Terraform", "service mesh networking", "observability tooling", "Go performance tuning", "CI/CD pipelines"]),
    "data": ("Data Infrastructure", "Data Infra", ["the data folks", "the pipeline people"], "pipelines and the warehouse",
             ["Apache Spark", "dbt modeling", "Kafka streaming", "data quality testing", "query optimization", "Airflow orchestration"]),
    "mobile": ("Mobile Apps", "Mobile", ["the app crew", "the mobile folks"], "the iOS and Android apps",
               ["SwiftUI", "Kotlin", "React Native", "mobile accessibility", "offline sync", "app store releases"]),
    "security": ("Security Engineering", "SecEng", ["the security folks", "the sec crew"], "application and cloud security",
                 ["threat modeling", "penetration testing", "identity and access management", "incident forensics", "applied cryptography", "SOC 2 compliance"]),
    "pm": ("Product Management", "PM", ["the product folks", "the PMs"], "roadmaps and requirements",
           ["roadmap planning", "pricing strategy", "user interviews", "A/B test design", "market sizing", "requirements writing"]),
    "design": ("Design Research", "Design", ["the designers", "the UX crew"], "research and visual design",
               ["usability testing", "design systems", "interaction design", "information architecture", "Figma prototyping", "survey design"]),
    "cs": ("Customer Success", "CS", ["the support folks", "the customer crew"], "onboarding and support",
           ["customer onboarding", "escalation handling", "renewals forecasting", "support tooling", "technical account management", "churn analysis"]),
    "bizops": ("Business Operations", "BizOps", ["the ops analysts", "the bizops crew"], "finance, vendors, and planning",
               ["financial modeling", "vendor contracts", "headcount planning", "SQL reporting", "procurement", "OKR tracking"]),
}
PROJECTS = [  # codename, owner team, description
    ("Atlas", "platform", "the internal service mesh and API gateway"),
    ("Nimbus", "platform", "the migration of batch jobs to the new compute cluster"),
    ("Heron", "data", "real-time event streaming for analytics"),
    ("Tundra", "data", "cold storage and data retention tooling"),
    ("Marlin", "mobile", "offline mode for the field app"),
    ("Zephyr", "mobile", "the push notification rework"),
    ("Kestrel", "security", "zero-trust access for internal tools"),
    ("Sable", "security", "the secrets management overhaul"),
    ("Pelican", "pm", "the usage-based pricing rollout"),
    ("Lumen", "pm", "the self-serve analytics dashboard"),
    ("Orchid", "design", "the unified design system"),
    ("Juniper", "design", "the redesigned onboarding flow"),
    ("Quartz", "cs", "the customer health scoring model"),
    ("Vireo", "cs", "in-app support chat"),
    ("Willow", "bizops", "vendor spend tracking"),
]
DECISION_KINDS = [  # action text; {P} = project mention
    "push the {P} launch to {date}", "adopt {tech} for {P}", "drop {feature} from the {P} scope",
    "approve two additional contractors for {P}", "freeze new feature work on {P} until {date}",
    "run a pilot of {P} with {customer}", "retire {legacy} in favor of {P}", "make {P} the default for all new teams",
]
TECH = ["PostgreSQL 16", "OpenTelemetry", "Rust for the ingestion service", "a managed Kafka service", "feature flags via an in-house service", "gRPC"]
FEATURES = ["the CSV export", "multi-region failover", "custom themes", "the legacy SDK shim", "bulk editing", "SMS fallback"]
CUSTOMERS = ["Brightwater Logistics", "Fennick Health", "Olmsted Retail", "Quillon Bank"]
LEGACY = ["the legacy cron scheduler", "the v1 reporting warehouse", "the old VPN", "the hand-maintained spreadsheet"]
SYMPTOMS = ["a latency spike on checkout", "missing events in dashboards", "login failures for some users", "duplicate push notifications",
            "stale data in reports", "app crashes on startup", "failed nightly jobs", "a spike in 5xx errors",
            "expired credentials in production", "slow page loads in the admin console", "incorrect invoice totals", "dropped support chats"]
CAUSES = ["an expired TLS certificate", "a misconfigured feature flag", "database connection pool exhaustion", "a schema change without a migration",
          "a full disk on a broker node", "a race condition in the sync client", "an overly aggressive rate limit", "a stale DNS record",
          "a bad config push", "a memory leak after the last deploy", "a timezone bug in batch scheduling", "a third-party API outage"]
MEETING_KINDS = ["{P} go/no-go review", "{T} weekly sync", "{D} leadership sync", "Architecture review board", "Quarterly roadmap review", "Customer escalation review"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 13)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def weekday(rng, start=dt.date(2026, 1, 12), end=dt.date(2026, 9, 25)):
    while True:
        d = start + dt.timedelta(days=rng.randrange((end - start).days))
        if d.weekday() < 5:
            return d


def build_world(seed):
    rng = random.Random(seed)
    names = rng.sample(NAMES, 60)
    lasts = rng.sample(LAST, 60)
    people = []
    for (first, pron, nick), last in zip(names, lasts):
        pid = f"per_{first.lower()}_{last.lower()}"
        people.append(dict(id=pid, name=f"{first} {last}", first=first, last=last, nickname=nick,
                           pronoun=pron, team=None, department=None, manager=None, role="member", skills=[]))
    it = iter(people)
    ceo = next(it); ceo["role"] = "ceo"
    depts, teams = [], []
    for did, dname, aliases, tkeys in DEPTS:
        head = next(it); head.update(role="dept_head", department=did, manager=ceo["id"])
        depts.append(dict(id=did, name=dname, aliases=aliases, head=head["id"], teams=[f"team_{k}" for k in tkeys]))
        for k in tkeys:
            name, short, informal, focus, _ = TEAMS[k]
            lead = next(it); lead.update(role="team_lead", team=f"team_{k}", department=did, manager=head["id"])
            members = [next(it) for _ in range(6)]
            for m in members:
                m.update(team=f"team_{k}", department=did, manager=lead["id"])
            teams.append(dict(id=f"team_{k}", name=name, short=short, informal=informal, focus=focus,
                              department=did, lead=lead["id"], members=[lead["id"]] + [m["id"] for m in members]))
    by_id = {p["id"]: p for p in people}
    team_by = {t["id"]: t for t in teams}
    all_skills = [s for v in TEAMS.values() for s in v[4]]
    for p in people:
        if p["team"]:
            pool = TEAMS[p["team"][5:]][4]
        else:
            dept_teams = [d[3] for d in DEPTS if d[0] == p["department"]] or [list(TEAMS)]
            pool = TEAMS[rng.choice(dept_teams[0])][4]
        p["skills"] = rng.sample(pool, 2) if rng.random() < 0.7 else [rng.choice(pool), rng.choice([s for s in all_skills if s not in pool])]

    projects = []
    for i, (code, tkey, desc) in enumerate(PROJECTS):
        team = team_by[f"team_{tkey}"]
        lead = rng.choice(team["members"])
        own = rng.sample([m for m in team["members"] if m != lead], 2)
        other = [p["id"] for p in people if p["team"] and p["team"] != team["id"]]
        projects.append(dict(id=f"proj_{code.lower()}", name=code, description=desc, owner_team=team["id"], lead=lead,
                             members=own + rng.sample(other, rng.choice([1, 2])), depends_on=[]))
    order = rng.sample(projects, len(projects))
    for i, pr in enumerate(order):
        if i:
            pr["depends_on"] = sorted(x["id"] for x in rng.sample(order[:i], min(i, rng.choice([0, 1, 1, 2]))))
    proj_by = {p["id"]: p for p in projects}

    dates = sorted(weekday(rng) for _ in range(16))
    meetings, decisions = [], []
    dec_projects = [p["id"] for p in rng.sample(projects, 15)] + [rng.choice(projects)["id"] for _ in range(10)]
    dec_meeting = list(range(16)) + [rng.randrange(16) for _ in range(9)]
    for m in range(16):
        first_proj = proj_by[dec_projects[m]]
        team = team_by[first_proj["owner_team"]]
        kind = rng.choice(MEETING_KINDS)
        title = kind.format(P=first_proj["name"], T=team["short"], D=next(d["name"] for d in depts if d["id"] == team["department"]))
        ents = [first_proj["id"]] if "{P}" in kind else [team["id"]] if "{T}" in kind else [team["department"]] if "{D}" in kind else []
        meetings.append(dict(id=f"mtg_{m + 1:02d}", title=title, title_entities=ents, date=dates[m].isoformat(), attendees=[]))
    for i, (pid, m) in enumerate(sorted(zip(dec_projects, dec_meeting), key=lambda x: x[1])):
        pr, mt = proj_by[pid], meetings[m]
        team = team_by[pr["owner_team"]]
        head = next(d["head"] for d in depts if d["id"] == team["department"])
        by = rng.choice([pr["lead"], team["lead"], head])
        mdate = dt.date.fromisoformat(mt["date"])
        text = rng.choice(DECISION_KINDS).format(
            P="{P}", date=(mdate + dt.timedelta(weeks=rng.randint(3, 8))).strftime("%B %-d"), tech=rng.choice(TECH),
            feature=rng.choice(FEATURES), customer=rng.choice(CUSTOMERS), legacy=rng.choice(LEGACY))
        decisions.append(dict(id=f"dec_{i + 1:02d}", meeting=mt["id"], date=mt["date"], decided_by=by, project=pid, text=text))
        extra = rng.sample([p["id"] for p in people], 2)
        mt["attendees"] = list(dict.fromkeys(mt["attendees"] + [by, pr["lead"], team["lead"]] + extra))

    incidents = []
    for i, (sym, cause) in enumerate(zip(rng.sample(SYMPTOMS, 12), rng.sample(CAUSES, 12))):
        pr = proj_by[dec_projects[i] if i < 6 else rng.choice(projects)["id"]]
        cs = team_by["team_cs"]["members"]
        reporter = rng.choice(cs) if rng.random() < 0.5 else rng.choice([p["id"] for p in people if p["role"] != "ceo"])
        fixers = [pr["lead"]] + pr["members"] + team_by["team_platform"]["members"][1:3]
        resolver = rng.choice([f for f in fixers if f != reporter])
        incidents.append(dict(id=f"INC-{1040 + i * 7}", date=weekday(rng).isoformat(), project=pr["id"], reported_by=reporter,
                              resolved_by=resolver, severity=rng.choice(["SEV1", "SEV2", "SEV2", "SEV3"]), symptom=sym, cause=cause))

    facts = []
    def fact(typ, s, o, ents):
        facts.append(dict(id=f"F{len(facts) + 1:04d}", type=typ, s=s, o=o, entities=ents))
    for p in people:
        if p["manager"]:
            fact("reports_to", p["id"], p["manager"], [p["id"], p["manager"]])
        if p["team"]:
            fact("member_of", p["id"], p["team"], [p["id"], p["team"]])
        for s in p["skills"]:
            fact("has_skill", p["id"], s, [p["id"]])
    for t in teams:
        fact("leads_team", t["id"], t["lead"], [t["id"], t["lead"]])
        fact("team_in_dept", t["id"], t["department"], [t["id"], t["department"]])
    for d in depts:
        fact("heads_dept", d["id"], d["head"], [d["id"], d["head"]])
    for pr in projects:
        fact("owns_project", pr["id"], pr["owner_team"], [pr["id"], pr["owner_team"]])
        fact("leads_project", pr["id"], pr["lead"], [pr["id"], pr["lead"]])
        for m in pr["members"]:
            fact("project_member", pr["id"], m, [pr["id"], m])
        for dep in pr["depends_on"]:
            fact("depends_on", pr["id"], dep, [pr["id"], dep])
    for d in decisions:
        fact("decision_what", d["id"], d["project"], [d["project"]])
        fact("decision_by", d["id"], d["decided_by"], [d["decided_by"], d["project"]])
        fact("decision_meeting", d["id"], d["meeting"], [d["project"]])
    for inc in incidents:
        fact("incident_project", inc["id"], inc["project"], [inc["project"]])
        fact("incident_reporter", inc["id"], inc["reported_by"], [inc["reported_by"]])
        fact("incident_resolver", inc["id"], inc["resolved_by"], [inc["resolved_by"]])
        fact("incident_cause", inc["id"], inc["cause"], [])

    return dict(seed=seed, company="Corvane Systems (fictional)", note="Synthetic ground truth for evaluation only.",
                departments=depts, teams=teams, people=people, projects=projects, meetings=meetings,
                decisions=decisions, incidents=incidents, facts=facts)


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    world = build_world(args.seed)
    path = out / "world" / "world.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(world, indent=1, ensure_ascii=False))
    print(f"world: {len(world['people'])} people, {len(world['teams'])} teams, {len(world['departments'])} departments, "
          f"{len(world['projects'])} projects, {len(world['meetings'])} meetings, {len(world['decisions'])} decisions, "
          f"{len(world['incidents'])} incidents, {len(world['facts'])} facts -> {path}")


if __name__ == "__main__":
    main()
