"""Structured test runner (injected into each sandbox repo as _renoir_runner.py).

Discovers tests/test_*.py, runs each test_* function with a per-test timeout
and per-test line coverage, and writes a single JSON file:

{
  "import_errors": {"helpers.py": {"exc_type": "SyntaxError", "msg": "...", "line": 12}},
  "tests": [{"name": ..., "file": ..., "outcome": "passed|failed|error|timeout",
             "exc_type": ..., "exc_msg": ..., "duration": ...,
             "frames": [{"file": "service.py", "line": 7, "func": "process_fee"}]}],
  "coverage": {"test_name": {"helpers.py": [2, 3, 5]}}
}

Runs standalone (stdlib + optional `coverage`); tests stay pytest-compatible.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import sys
import time
import traceback

try:
    import coverage as _coverage
except Exception:  # pragma: no cover
    _coverage = None


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def _rel(path: str, root: str) -> str:
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-test-timeout", type=int, default=5)
    args = ap.parse_args()

    root = os.getcwd()
    sys.path.insert(0, root)

    result = {"import_errors": {}, "tests": [], "coverage": {}}

    # ---- import root modules first (so coverage sees call-time lines only)
    root_mods = sorted(f for f in os.listdir(root)
                       if f.endswith(".py") and not f.startswith("_"))
    order = sorted(root_mods, key=lambda f: (f != "config.py", f))
    modules = {}
    for f in order:
        name = f[:-3]
        try:
            modules[name] = importlib.import_module(name)
        except SyntaxError as e:
            result["import_errors"][_rel(e.filename or f, root)] = {
                "exc_type": "SyntaxError", "msg": str(e.msg), "line": e.lineno or 0}
        except Exception as e:
            tb = traceback.extract_tb(sys.exc_info()[2])
            line = 0
            for fr in tb:
                if _rel(fr.filename, root) == f:
                    line = fr.lineno
            result["import_errors"][f] = {
                "exc_type": type(e).__name__, "msg": str(e), "line": line}

    # ---- discover tests
    test_files = []
    tdir = os.path.join(root, "tests")
    if os.path.isdir(tdir):
        test_files = sorted(f for f in os.listdir(tdir)
                            if f.startswith("test") and f.endswith(".py"))
    include = [os.path.join(root, f) for f in root_mods]

    signal.signal(signal.SIGALRM, _alarm)

    for tf in test_files:
        tpath = os.path.join("tests", tf)
        mod_name = "tests_" + tf[:-3]
        try:
            spec = importlib.util.spec_from_file_location(
                mod_name, os.path.join(tdir, tf))
            tmod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tmod)
        except Exception as e:
            # every test in this file is unrunnable
            result["tests"].append({
                "name": f"<import:{tf}>", "file": tpath, "outcome": "error",
                "exc_type": type(e).__name__, "exc_msg": str(e),
                "duration": 0.0, "frames": _frames(e, root)})
            continue
        fns = [(getattr(tmod, n).__code__.co_firstlineno, n, getattr(tmod, n))
               for n in dir(tmod)
               if n.startswith("test") and callable(getattr(tmod, n))]
        for _, name, fn in sorted(fns):
            cov = None
            if _coverage is not None:
                cov = _coverage.Coverage(data_file=None, include=include)
                cov.start()
            t0 = time.time()
            outcome, exc_type, exc_msg, frames = "passed", None, None, []
            signal.alarm(args.per_test_timeout)
            try:
                fn()
            except _Timeout:
                outcome, exc_type, exc_msg = "timeout", "Timeout", "per-test timeout"
            except AssertionError as e:
                outcome, exc_type, exc_msg = "failed", "AssertionError", str(e)
                frames = _frames(e, root)
            except Exception as e:  # noqa: BLE001
                outcome, exc_type, exc_msg = "error", type(e).__name__, str(e)
                frames = _frames(e, root)
            finally:
                signal.alarm(0)
                dur = time.time() - t0
                if cov is not None:
                    cov.stop()
                    data = cov.get_data()
                    cmap = {}
                    for fpath in data.measured_files():
                        rel = _rel(fpath, root)
                        lines = sorted(data.lines(fpath) or [])
                        if lines:
                            cmap[rel] = lines
                    result["coverage"][name] = cmap
            result["tests"].append({
                "name": name, "file": tpath, "outcome": outcome,
                "exc_type": exc_type, "exc_msg": (exc_msg or "")[:500],
                "duration": round(dur, 4), "frames": frames})

    with open(args.out, "w") as f:
        json.dump(result, f)


def _frames(exc: BaseException, root: str):
    out = []
    for fr in traceback.extract_tb(exc.__traceback__):
        rel = _rel(fr.filename, root)
        if rel.startswith("..") or os.path.isabs(rel):
            continue  # frames outside the repo (runner itself, stdlib)
        if rel == "_renoir_runner.py":
            continue
        out.append({"file": rel, "line": fr.lineno, "func": fr.name})
    return out


if __name__ == "__main__":
    main()
