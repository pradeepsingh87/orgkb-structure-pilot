"""Retrieval-stage metrics and bootstrap confidence intervals."""
import numpy as np

from .common import ANSWERABLE


def score_question(q, retrieved_ids):
    got = set(retrieved_ids)
    hits = [bool(got & set(g)) for g in q["evidence_groups"]]
    return dict(full_support=float(all(hits)), group_recall=float(np.mean(hits)), groups_hit=hits)


def summarize(rows):
    """rows: per-question dicts with type, full_support, group_recall, calls, examined, latency_ms."""
    out = {}
    groups = {t: [r for r in rows if r["type"] == t] for t in ANSWERABLE}
    groups["overall"] = [r for r in rows if r["type"] in ANSWERABLE]
    for name, rs in groups.items():
        if not rs:
            continue
        out[name] = dict(
            n=len(rs),
            full_support=float(np.mean([r["full_support"] for r in rs])),
            group_recall=float(np.mean([r["group_recall"] for r in rs])),
            calls=float(np.mean([r["calls"] for r in rs])),
            examined=float(np.mean([r["examined"] for r in rs])),
            latency_ms=float(np.mean([r["latency_ms"] for r in rs])),
        )
    return out


def bootstrap_indices(types, n_boot=1000, seed=13):
    """Paired resample indices: within each answerable type, and stratified by type for overall."""
    rng = np.random.default_rng(seed)
    types = np.asarray(types)
    by_type = {t: np.flatnonzero(types == t) for t in ANSWERABLE}
    idx = {t: [] for t in ANSWERABLE}
    idx["overall"] = []
    for _ in range(n_boot):
        parts = []
        for t in ANSWERABLE:
            s = rng.choice(by_type[t], size=len(by_type[t]), replace=True)
            idx[t].append(s)
            parts.append(s)
        idx["overall"].append(np.concatenate(parts))
    return idx


def ci(values, idx_list):
    v = np.asarray(values, dtype=float)
    stats = np.array([v[s].mean() for s in idx_list])
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]
