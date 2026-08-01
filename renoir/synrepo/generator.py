"""SynRepo generator.

Pipeline per repo:
  1. sample a layout (files, #leaves, #services, class?) and service plan;
  2. instantiate leaf templates (typed), then composition templates that call
     them — this induces the cross-file call DAG;
  3. emit module sources (imports derived from calls/reads);
  4. execute the *clean* defs in-process to compute expected outputs;
  5. emit tests whose assert literals are those outputs (pass-by-construction;
     the harness's execute-and-filter step re-verifies in a subprocess).

Holdouts: `holdout_families` removes template families from generation
(compositional split); seeds partition train/val/test repos.
"""
from __future__ import annotations

import builtins
from dataclasses import dataclass, field

from ..utils import rng_from
from . import templates as T
from .spec import ClassSpec, ConstSpec, FuncSpec, RepoSpec, TestSpec


@dataclass
class GenConfig:
    families: list[str] = field(default_factory=lambda: list(T.LEAF_TEMPLATES))
    holdout_families: list[str] = field(default_factory=list)
    n_leaf: tuple[int, int] = (3, 7)
    n_service: tuple[int, int] = (1, 4)
    p_serializer: float = 0.5
    p_class: float = 0.35
    p_split_helpers: float = 0.4
    tests_per_func: tuple[int, int] = (1, 2)
    max_expected_retries: int = 20

    def active_families(self) -> list[str]:
        return [f for f in self.families if f not in self.holdout_families]


SVC_KINDS = ["svc_chain", "svc_route", "svc_rate_apply", "svc_combine", "svc_ledger"]


def generate_repo(cfg: GenConfig, seed: int, salt: str = "synrepo") -> RepoSpec:
    rng = rng_from(salt, seed)
    ctx = T.GenContext(rng=rng)
    fams = cfg.active_families()
    unary_num = [f for f in fams if f in T.NUM_UNARY]
    unary_text = [f for f in fams if f in T.TEXT_UNARY]

    include_class = rng.random() < cfg.p_class
    split_helpers = rng.random() < cfg.p_split_helpers
    helper_files = ["helpers.py"] + (["util.py"] if split_helpers else [])

    # ---- service plan --------------------------------------------------
    n_svc = rng.randint(*cfg.n_service)
    allowed_svc = list(SVC_KINDS)
    if "rate_lookup" not in fams or "apply_rate" not in fams:
        allowed_svc.remove("svc_rate_apply")
    if "threshold_flag" not in fams or len(unary_num) == 0:
        allowed_svc.remove("svc_route")
    if not include_class:
        allowed_svc.remove("svc_ledger")
    if len(unary_num) == 0 and len(unary_text) == 0:
        allowed_svc.remove("svc_chain")
    if len(unary_num) == 0:
        allowed_svc.remove("svc_combine")
    svc_plan = [rng.choice(allowed_svc) for _ in range(n_svc)]
    if include_class and "svc_ledger" not in svc_plan and "svc_ledger" in allowed_svc:
        svc_plan[rng.randrange(len(svc_plan))] = "svc_ledger"

    # ---- instantiate leaves -------------------------------------------
    leaves: list[FuncSpec] = []
    samplers: dict[str, object] = {}
    bad_samplers: dict[str, object] = {}

    def add_leaf(fam: str) -> FuncSpec:
        file = rng.choice(helper_files)
        spec, sampler, bad = T.LEAF_TEMPLATES[fam](ctx, file)
        leaves.append(spec)
        samplers[spec.name] = sampler
        if bad is not None:
            bad_samplers[spec.name] = bad
        return spec

    # leaves demanded by the service plan
    need: list[str] = []
    for kind in svc_plan:
        if kind == "svc_rate_apply":
            need += ["rate_lookup", "apply_rate"]
        elif kind == "svc_route":
            need += ["threshold_flag"] + rng.sample(unary_num, k=min(2, len(unary_num)))
        elif kind == "svc_chain":
            pool = unary_num if (unary_num and (not unary_text or rng.random() < 0.7)) else unary_text
            need += [rng.choice(pool) for _ in range(rng.randint(2, 3))]
        elif kind == "svc_combine":
            need += [rng.choice(unary_num) for _ in range(2)]
        elif kind == "svc_ledger":
            need += [rng.choice(unary_num)] if unary_num else ["affine"]
    by_fam: dict[str, list[FuncSpec]] = {}
    for fam in need:
        if len(by_fam.get(fam, [])) < 2:  # cap duplicates per family
            by_fam.setdefault(fam, []).append(add_leaf(fam))

    # distractor leaves up to n_leaf
    lo, hi = cfg.n_leaf
    target_n = rng.randint(lo, hi)
    fill_pool = [f for f in fams]
    while len(leaves) < target_n and fill_pool:
        fam = rng.choice(fill_pool)
        if sum(1 for l in leaves if l.template_id == fam) >= 2:
            fill_pool.remove(fam)
            continue
        add_leaf(fam)

    def leaves_of(fams_: set[str], out: str | None = None) -> list[FuncSpec]:
        return [l for l in leaves if l.template_id in fams_ and
                (out is None or l.out_type == out)]

    # ---- class ---------------------------------------------------------
    classes: list[ClassSpec] = []
    methods: list[FuncSpec] = []
    cname = None
    if include_class:
        cname, ms = T.t_ledger_class(ctx, "models.py")
        classes.append(ClassSpec(name=cname, file="models.py", methods=ms))
        methods = ms

    # ---- services ------------------------------------------------------
    services: list[FuncSpec] = []
    for kind in svc_plan:
        if kind == "svc_chain":
            num_links = leaves_of(T.NUM_UNARY)
            txt_links = leaves_of(T.TEXT_UNARY)
            pool = num_links if (num_links and (not txt_links or rng.random() < 0.7)) else txt_links
            if len(pool) < 2:
                continue
            links = rng.sample(pool, k=min(rng.randint(2, 3), len(pool)))
            # validators first so downstream sees positive values
            links.sort(key=lambda l: 0 if l.template_id == "validate_positive" else 1)
            spec, sampler = T.c_chain(ctx, "service.py", links)
        elif kind == "svc_route":
            flags = leaves_of({"threshold_flag"})
            arms = leaves_of(T.NUM_UNARY - {"validate_positive"}) or leaves_of(T.NUM_UNARY)
            if not flags or len(arms) < 2:
                continue
            a, b = rng.sample(arms, k=2)
            spec, sampler = T.c_route(ctx, "service.py", rng.choice(flags), a, b)
        elif kind == "svc_rate_apply":
            lookups = leaves_of({"rate_lookup"})
            appliers = leaves_of({"apply_rate"})
            if not lookups or not appliers:
                continue
            spec, sampler = T.c_rate_apply(ctx, "service.py", rng.choice(lookups),
                                           rng.choice(appliers))
        elif kind == "svc_combine":
            arms = leaves_of(T.NUM_UNARY - {"validate_positive"}) or leaves_of(T.NUM_UNARY)
            if len(arms) < 2:
                continue
            a, b = rng.sample(arms, k=2)
            spec, sampler = T.c_combine(ctx, "service.py", a, b)
        elif kind == "svc_ledger":
            helpers_num = leaves_of(T.NUM_UNARY - {"validate_positive"}) or leaves_of(T.NUM_UNARY)
            if cname is None or not helpers_num:
                continue
            spec, sampler = T.c_ledger_service(ctx, "service.py", cname,
                                               rng.choice(helpers_num))
        else:  # pragma: no cover
            continue
        services.append(spec)
        samplers[spec.name] = sampler

    if not services:  # degenerate sample; force a chain from whatever exists
        pool = leaves_of(T.NUM_UNARY) or leaves_of(T.TEXT_UNARY)
        if len(pool) >= 2:
            spec, sampler = T.c_chain(ctx, "service.py", rng.sample(pool, k=2))
            services.append(spec)
            samplers[spec.name] = sampler

    # ---- serializer ----------------------------------------------------
    serializers: list[FuncSpec] = []
    if services and rng.random() < cfg.p_serializer:
        svc = rng.choice([s for s in services if s.out_type in ("num", "text")] or services)
        spec, _ = T.c_summarize(ctx, "serializer.py", svc)
        serializers.append(spec)
        samplers[spec.name] = samplers[svc.name]

    all_funcs = leaves + methods + services + serializers

    # ---- symbol table & emission --------------------------------------
    def_module: dict[str, str] = {}
    for l in leaves:
        def_module[l.name] = l.file
    for s in services:
        def_module[s.name] = "service.py"
    for s in serializers:
        def_module[s.name] = "serializer.py"
    if cname:
        def_module[cname] = "models.py"
    for c in ctx.consts:
        def_module[c.name] = "config.py"

    files: dict[str, str] = {}
    if ctx.consts:
        files["config.py"] = "\n".join(f"{c.name} = {c.value_src}" for c in ctx.consts) + "\n"

    def emit_module(path: str, funcs: list[FuncSpec], class_specs: list[ClassSpec]):
        ext: dict[str, set[str]] = {}
        for f in funcs:
            for sym in list(f.reads) + [c for c in f.calls if "." not in c]:
                src = def_module.get(sym)
                if src and src != path:
                    ext.setdefault(src, set()).add(sym)
        lines: list[str] = []
        for src in sorted(ext):
            mod = src[:-3]
            lines.append(f"from {mod} import {', '.join(sorted(ext[src]))}")
        if lines:
            lines.append("")
            lines.append("")
        for cs in class_specs:
            lines.append(f"class {cs.name}:")
            lines.append("    def __init__(self):")
            lines.append("        self.entries = []")
            for m in cs.methods:
                lines.append("")
                lines.append(f"    def {m.name}({', '.join(m.params)}):")
                for bl in m.body_lines:
                    lines.append(f"        {bl}")
            lines.append("")
            lines.append("")
        for i, f in enumerate(funcs):
            lines.append(f.def_line())
            for bl in f.body_lines:
                lines.append(f"    {bl}")
            if i != len(funcs) - 1:
                lines.append("")
                lines.append("")
        return "\n".join(lines).rstrip("\n") + "\n"

    for hf in helper_files:
        fl = [l for l in leaves if l.file == hf]
        if fl:
            files[hf] = emit_module(hf, fl, [])
    if classes:
        files["models.py"] = emit_module("models.py", [], classes)
    if services:
        files["service.py"] = emit_module("service.py", services, [])
    if serializers:
        files["serializer.py"] = emit_module("serializer.py", serializers, [])

    # ---- expected-value namespaces ------------------------------------
    order = ["config.py"] + helper_files + ["models.py", "service.py", "serializer.py"]
    module_ns: dict[str, dict] = {}
    for path in order:
        if path not in files:
            continue
        src = files[path]
        defs_only = "\n".join(ln for ln in src.splitlines()
                              if not ln.startswith("from ") and not ln.startswith("import "))
        g: dict = {"__builtins__": builtins}
        for prev in module_ns.values():
            for k, v in prev.items():
                if not k.startswith("__"):
                    g[k] = v
        exec(compile(defs_only, path, "exec"), g)  # noqa: S102 (generator-owned code)
        module_ns[path] = g

    def call_clean(fn_name: str, args: tuple):
        for ns in module_ns.values():
            if fn_name in ns:
                return ns[fn_name](*args)
        raise KeyError(fn_name)

    # ---- tests ---------------------------------------------------------
    tests: list[TestSpec] = []
    used_test_names: set[str] = set()

    def tname(base: str) -> str:
        n, i = f"test_{base}", 2
        while n in used_test_names:
            n = f"test_{base}_{i}"
            i += 1
        used_test_names.add(n)
        return n

    def emit_value_test(fn: FuncSpec, file: str, is_integration: bool):
        sampler = samplers.get(fn.name)
        if sampler is None:
            return
        k = rng.randint(*cfg.tests_per_func)
        for _ in range(k):
            out, args = None, None
            for _ in range(cfg.max_expected_retries):
                cand = sampler(rng)
                try:
                    out = call_clean(fn.name, cand)
                    args = cand
                    break
                except Exception:
                    continue
            if args is None:
                continue
            arg_src = ", ".join(repr(a) for a in args)
            name = tname(fn.name)
            body = [f"assert {fn.name}({arg_src}) == {out!r}"]
            spec = FuncSpec(name=name, qualname=name, file=file, kind="test",
                            params=[], in_types=[], out_type="none",
                            body_lines=body, calls=[fn.name], reads=[],
                            template_id="test_value")
            tests.append(TestSpec(func=spec, targets=[fn.node_id],
                                  is_integration=is_integration))

    def emit_raises_test(fn: FuncSpec, file: str):
        bad = bad_samplers.get(fn.name)
        if bad is None:
            return
        args = bad(rng)
        arg_src = ", ".join(repr(a) for a in args)
        name = tname(f"{fn.name}_raises")
        body = ["try:",
                f"    {fn.name}({arg_src})",
                "except ValueError:",
                "    return",
                "raise AssertionError(\"expected ValueError\")"]
        spec = FuncSpec(name=name, qualname=name, file=file, kind="test",
                        params=[], in_types=[], out_type="none",
                        body_lines=body, calls=[fn.name], reads=[],
                        template_id="test_raises")
        tests.append(TestSpec(func=spec, targets=[fn.node_id]))

    def emit_class_test(cs: ClassSpec, file: str):
        vals = [rng.randint(1, 40) for _ in range(rng.randint(2, 4))]
        ns = module_ns.get("models.py", {})
        inst = ns[cs.name]()
        for v in vals:
            inst.add(v)
        out = inst.total()
        name = tname(f"{cs.name.lower()}_flow")
        body = [f"led = {cs.name}()"] + [f"led.add({v})" for v in vals] + \
               [f"assert led.total() == {out!r}"]
        spec = FuncSpec(name=name, qualname=name, file=file, kind="test",
                        params=[], in_types=[], out_type="none",
                        body_lines=body,
                        calls=[cs.name, f"{cs.name}.add", f"{cs.name}.total"],
                        reads=[], template_id="test_class")
        targets = [m.node_id for m in cs.methods]
        tests.append(TestSpec(func=spec, targets=targets))

    for l in leaves:
        emit_value_test(l, "tests/test_core.py", is_integration=False)
        emit_raises_test(l, "tests/test_core.py")
    for cs in classes:
        emit_class_test(cs, "tests/test_core.py")
    for s in services:
        emit_value_test(s, "tests/test_service.py", is_integration=True)
    for s in serializers:
        emit_value_test(s, "tests/test_service.py", is_integration=True)

    # ---- emit test files ----------------------------------------------
    by_file: dict[str, list[TestSpec]] = {}
    for t in tests:
        by_file.setdefault(t.func.file, []).append(t)
    for path, ts in by_file.items():
        ext: dict[str, set[str]] = {}
        for t in ts:
            for c in t.func.calls:
                base = c.split(".")[0]
                src = def_module.get(base)
                if src:
                    ext.setdefault(src, set()).add(base)
        lines = []
        for src in sorted(ext):
            lines.append(f"from {src[:-3]} import {', '.join(sorted(ext[src]))}")
        lines.append("")
        lines.append("")
        for i, t in enumerate(ts):
            lines.append(f"def {t.func.name}():")
            for bl in t.func.body_lines:
                lines.append(f"    {bl}")
            if i != len(ts) - 1:
                lines.append("")
                lines.append("")
        files[path] = "\n".join(lines).rstrip("\n") + "\n"

    fam_used = sorted({f.template_id for f in all_funcs})
    return RepoSpec(
        repo_id=f"repo_{seed:06d}",
        seed=seed,
        files=files,
        consts=list(ctx.consts),
        funcs=all_funcs,
        classes=classes,
        tests=tests,
        template_families=fam_used,
        meta={
            "n_files": len([f for f in files if not f.startswith("tests/")]),
            "n_funcs": len(all_funcs),
            "n_tests": len(tests),
            "helper_files": helper_files,
        },
    )
