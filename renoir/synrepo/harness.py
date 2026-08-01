"""Sandboxed execution harness + evidence extraction.

run_repo(files) writes the repo to a temp dir, injects the structured runner,
executes it in a subprocess with a global timeout, and parses the JSON result.
Evidence helpers turn the raw result into the dynamic-graph features used by
localization and re-masking policies: failure classification (§3.5 taxonomy),
frame->node mapping, and per-node coverage spectra (Ochiai).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .graph import RepoGraph

_RUNNER_SRC = Path(__file__).with_name("runner_template.py")


@dataclass
class TestResult:
    name: str
    file: str
    outcome: str            # passed | failed | error | timeout
    exc_type: str | None
    exc_msg: str | None
    duration: float
    frames: list[dict]      # [{file, line, func}] innermost last


@dataclass
class ExecResult:
    ok: bool
    global_timeout: bool
    import_errors: dict[str, dict]
    tests: list[TestResult]
    coverage: dict[str, dict[str, list[int]]]   # test -> file -> lines
    wall_time: float
    raw: dict = field(default_factory=dict)

    @property
    def failing(self) -> list[TestResult]:
        return [t for t in self.tests if t.outcome != "passed"]

    @property
    def passing(self) -> list[TestResult]:
        return [t for t in self.tests if t.outcome == "passed"]

    def failing_names(self) -> set[str]:
        return {t.name for t in self.failing}

    def passing_names(self) -> set[str]:
        return {t.name for t in self.passing}


def run_repo(files: dict[str, str], timeout: int = 60,
             per_test_timeout: int = 5, keep_dir: bool = False) -> ExecResult:
    tmp = tempfile.mkdtemp(prefix="renoir_repo_")
    try:
        for rel, src in files.items():
            p = Path(tmp) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src)
        shutil.copy(_RUNNER_SRC, Path(tmp) / "_renoir_runner.py")
        out_path = Path(tmp) / "_renoir_results.json"
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        import time as _t
        t0 = _t.time()
        try:
            proc = subprocess.run(
                [sys.executable, "_renoir_runner.py", "--out",
                 str(out_path), "--per-test-timeout", str(per_test_timeout)],
                cwd=tmp, env=env, timeout=timeout,
                capture_output=True, text=True)
            gto = False
        except subprocess.TimeoutExpired:
            gto = True
            proc = None
        wall = _t.time() - t0
        if gto or not out_path.exists():
            return ExecResult(ok=False, global_timeout=True, import_errors={},
                              tests=[], coverage={}, wall_time=wall,
                              raw={"stderr": proc.stderr[-2000:] if proc else ""})
        with open(out_path) as f:
            raw = json.load(f)
        tests = [TestResult(**t) for t in raw["tests"]]
        ok = (not raw["import_errors"]) and all(t.outcome == "passed" for t in tests) \
            and len(tests) > 0
        return ExecResult(ok=ok, global_timeout=False,
                          import_errors=raw["import_errors"], tests=tests,
                          coverage=raw.get("coverage", {}), wall_time=wall, raw=raw)
    finally:
        if not keep_dir:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- evidence

FAILURE_SYNTAX = "syntax"          # import/compile error
FAILURE_SIGNATURE = "signature"    # TypeError on call arity / missing symbol
FAILURE_EXCEPTION = "exception"    # runtime exception in repo code
FAILURE_ASSERTION = "assertion"    # wrong value at an assert
FAILURE_TIMEOUT = "timeout"


def classify_failure(res: ExecResult, test: TestResult | None = None) -> str:
    """§3.5 failure taxonomy for the (first) failing evidence in `res`."""
    if res.global_timeout:
        return FAILURE_TIMEOUT
    if res.import_errors:
        any_syntax = any(v["exc_type"] == "SyntaxError"
                         for v in res.import_errors.values())
        return FAILURE_SYNTAX if any_syntax else FAILURE_EXCEPTION
    t = test or (res.failing[0] if res.failing else None)
    if t is None:
        return "none"
    if t.outcome == "timeout":
        return FAILURE_TIMEOUT
    if t.exc_type == "AssertionError":
        return FAILURE_ASSERTION
    if t.exc_type in ("TypeError", "NameError", "AttributeError", "ImportError"):
        return FAILURE_SIGNATURE
    return FAILURE_EXCEPTION


def frames_to_nodes(graph: RepoGraph, test: TestResult) -> list[str]:
    """Ordered node ids for a failing test's traceback (outermost -> innermost),
    de-duplicated, repo files only."""
    seen, out = set(), []
    for fr in test.frames:
        nid = graph.map_frame(fr["file"], fr["line"])
        if nid and nid not in seen:
            seen.add(nid)
            out.append(nid)
    return out


def node_coverage_sets(graph: RepoGraph, res: ExecResult) -> dict[str, dict[str, bool]]:
    """node_id -> {test_name: covered?} using line-range intersection."""
    spans = {n.id: (n.file, n.lineno, n.end_lineno)
             for n in graph.nodes.values() if n.kind != "class"}
    out: dict[str, dict[str, bool]] = {nid: {} for nid in spans}
    for tname, files in res.coverage.items():
        for nid, (f, a, b) in spans.items():
            lines = files.get(f)
            cov = bool(lines) and any(a <= ln <= b for ln in lines)
            out[nid][tname] = cov
    return out


def ochiai_scores(graph: RepoGraph, res: ExecResult) -> dict[str, float]:
    """Classic spectrum-based suspiciousness per node."""
    import math
    cov = node_coverage_sets(graph, res)
    fail, pas = res.failing_names(), res.passing_names()
    n_f = max(1, len(fail))
    scores: dict[str, float] = {}
    for nid, per_test in cov.items():
        ef = sum(1 for t in fail if per_test.get(t))
        ep = sum(1 for t in pas if per_test.get(t))
        denom = math.sqrt(n_f * (ef + ep)) if (ef + ep) else 0.0
        scores[nid] = (ef / denom) if denom else 0.0
    return scores


def import_error_nodes(graph: RepoGraph, res: ExecResult) -> list[str]:
    out = []
    for f, info in res.import_errors.items():
        nid = graph.map_frame(f, int(info.get("line") or 0))
        if nid:
            out.append(nid)
        else:
            # syntax error between blocks: attribute to every node in the file
            out.extend(n.id for n in graph.nodes.values()
                       if n.file == f and n.kind != "class")
    return sorted(set(out))
