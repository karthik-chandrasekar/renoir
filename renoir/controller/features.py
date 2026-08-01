"""Per-node evidence features (the s_v decomposition of §3.5, pilot version).

All features are computable at repair time (no ground truth): traceback
membership/depth, exception-message name matches, per-test coverage spectra
(Ochiai), call-graph distance to failing tests, node metadata, and the
loop-state feature changed_last_round.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..synrepo.graph import CONTRACT_EDGES, RepoGraph
from ..synrepo.harness import (ExecResult, frames_to_nodes, import_error_nodes,
                               node_coverage_sets, ochiai_scores)

FEATURE_NAMES = [
    "in_trace", "deepest_frame", "trace_depth", "name_in_exc_msg",
    "ochiai", "cov_fail_frac", "cov_pass_frac", "inv_call_dist",
    "is_const", "is_method", "size_norm", "changed_last_round",
    "import_error", "name_in_failing_test",
]


@dataclass
class NodeFeatures:
    node_id: str
    values: dict[str, float]

    def vector(self) -> list[float]:
        return [self.values[k] for k in FEATURE_NAMES]


def compute_features(graph: RepoGraph, res: ExecResult,
                     changed_last_round: set[str] | None = None,
                     ) -> dict[str, NodeFeatures]:
    changed_last_round = changed_last_round or set()
    code = graph.code_nodes()
    feats: dict[str, dict[str, float]] = {
        n.id: {k: 0.0 for k in FEATURE_NAMES} for n in code}

    # --- traceback features
    failing = res.failing
    for t in failing:
        chain = [nid for nid in frames_to_nodes(graph, t)
                 if nid in feats and graph.nodes[nid].kind != "test"]
        for pos, nid in enumerate(chain):
            depth = (pos + 1) / len(chain)
            f = feats[nid]
            f["in_trace"] = 1.0
            f["trace_depth"] = max(f["trace_depth"], depth)
        if chain:
            feats[chain[-1]]["deepest_frame"] = 1.0

    # --- exception-message / test-name name matches
    for t in failing:
        msg = (t.exc_msg or "")
        for n in code:
            if n.name and n.name in msg:
                feats[n.id]["name_in_exc_msg"] = 1.0
            if n.name and n.name in t.name:
                feats[n.id]["name_in_failing_test"] = 1.0

    # --- coverage spectra
    och = ochiai_scores(graph, res)
    cov = node_coverage_sets(graph, res)
    n_fail = max(1, len(res.failing_names()))
    n_pass = max(1, len(res.passing_names()))
    for n in code:
        feats[n.id]["ochiai"] = och.get(n.id, 0.0)
        per = cov.get(n.id, {})
        feats[n.id]["cov_fail_frac"] = sum(
            1 for t in res.failing_names() if per.get(t)) / n_fail
        feats[n.id]["cov_pass_frac"] = sum(
            1 for t in res.passing_names() if per.get(t)) / n_pass

    # --- call-graph distance to failing tests
    fail_test_nodes = []
    for t in failing:
        for n in graph.nodes.values():
            if n.kind == "test" and n.name == t.name:
                fail_test_nodes.append(n.id)
    for n in code:
        if fail_test_nodes:
            d = min(graph.distance(tn, n.id, CONTRACT_EDGES, max_d=6)
                    for tn in fail_test_nodes)
            feats[n.id]["inv_call_dist"] = 1.0 / (1.0 + d)

    # --- metadata & loop state
    max_size = max((n.end_lineno - n.lineno + 1) for n in code) if code else 1
    for n in code:
        feats[n.id]["is_const"] = 1.0 if n.kind == "const" else 0.0
        feats[n.id]["is_method"] = 1.0 if n.kind == "method" else 0.0
        feats[n.id]["size_norm"] = (n.end_lineno - n.lineno + 1) / max_size
        if n.id in changed_last_round:
            feats[n.id]["changed_last_round"] = 1.0

    # --- import/syntax evidence
    for nid in import_error_nodes(graph, res):
        if nid in feats:
            feats[nid]["import_error"] = 1.0

    return {nid: NodeFeatures(nid, v) for nid, v in feats.items()}
