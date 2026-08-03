"""Trace-heuristic fault localization (policy arm (d), gate G0).

Fixed-weight combination of trace evidence: exception-message name matches,
deepest in-repo frame, trace membership, Ochiai, and call-graph proximity to
failing tests. Constant nodes (invisible to per-test line coverage, since they
execute at import time) inherit a discounted score from their readers via
READS edges — mirroring the score-propagation term of §3.5.

`use_test_names=False` is the preregistered G0 heuristic (trace evidence
only); the test-name-augmented variant is reported as a secondary number.
"""
from __future__ import annotations

from ..synrepo.graph import RepoGraph
from ..synrepo.harness import ExecResult
from .features import compute_features

W_PRIMARY = {
    "name_in_exc_msg": 8.0,
    "deepest_frame": 5.0,
    "in_trace": 3.0,
    "import_error": 8.0,
    "ochiai": 3.0,
    "inv_call_dist": 1.5,
    "cov_fail_frac": 0.3,
    "changed_last_round": -4.0,
}

# Failure-typed weight overrides (§3.5: evidence topology depends on failure
# class). changed_last_round < 0 is the loop-state exploration term: a block
# that was edited and whose failures persist drops in rank next round, so
# rounds explore the ranking instead of retrying identically.
W_BY_CLASS = {
    "signature": {"name_in_exc_msg": 12.0, "deepest_frame": 1.5, "in_trace": 2.0,
                  "ochiai": 2.0, "inv_call_dist": 1.5, "import_error": 8.0,
                  "cov_fail_frac": 0.3, "changed_last_round": -4.0},
    "exception": {"name_in_exc_msg": 6.0, "deepest_frame": 6.0, "in_trace": 3.0,
                  "ochiai": 3.0, "inv_call_dist": 1.5, "import_error": 8.0,
                  "cov_fail_frac": 0.3, "changed_last_round": -4.0},
    "assertion": {"name_in_exc_msg": 4.0, "deepest_frame": 2.0, "in_trace": 2.0,
                  "ochiai": 4.0, "inv_call_dist": 2.0, "import_error": 8.0,
                  "cov_fail_frac": 1.0, "changed_last_round": -4.0},
    "syntax": {"import_error": 12.0, "ochiai": 1.0, "changed_last_round": -4.0},
}


def heuristic_scores(graph: RepoGraph, res: ExecResult,
                     changed_last_round: set[str] | None = None,
                     use_test_names: bool = False) -> dict[str, float]:
    from ..synrepo.harness import classify_failure, node_coverage_sets

    feats = compute_features(graph, res, changed_last_round)
    fclass = classify_failure(res)
    w = dict(W_BY_CLASS.get(fclass, W_PRIMARY))
    if use_test_names:
        w["name_in_failing_test"] = 4.0
    scores = {nid: sum(w.get(k, 0.0) * v for k, v in f.values.items())
              for nid, f in feats.items()}

    # Const explaining-away: constants execute at import time and are invisible
    # to per-test coverage, so they inherit from their readers via READS edges.
    # A constant that explains failures in >=2 distinct readers outranks any
    # single reader (common-cause preference); with one failing reader the
    # const stays just below it (value-level ambiguity is unresolvable from
    # coverage alone — reported as a known limitation).
    cov = node_coverage_sets(graph, res)
    fail_names = res.failing_names()
    for nid, n in graph.nodes.items():
        if n.kind != "const" or nid not in scores:
            continue
        readers = [a for a, b, t in graph.edges if t == "READS" and b == nid]
        if not readers:
            continue
        failing_readers = sum(
            1 for r in readers
            if any(cov.get(r, {}).get(t) for t in fail_names))
        prop = 0.9 * max(scores.get(r, 0.0) for r in readers)
        if failing_readers >= 2:
            prop = 1.1 * max(scores.get(r, 0.0) for r in readers) + 0.5
        scores[nid] = max(scores[nid], prop)
    return scores


def rank_nodes(scores: dict[str, float]) -> list[str]:
    return [nid for nid, _ in
            sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def topk_hit(ranking: list[str], truth: list[str], k: int) -> bool:
    """Any-hit: at least one ground-truth node in the top k."""
    top = set(ranking[:k])
    return any(t in top for t in truth)
