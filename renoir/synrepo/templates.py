"""Body-template families for SynRepo.

Every template instantiates a FuncSpec with:
  - a typed interface (in_types -> out_type) so composition templates can
    build well-typed call chains;
  - a body whose semantics are pinned down by constants + tests (the
    "inferability" requirement: name + neighbors + tests determine the body);
  - an input sampler used by the generator to compute expected outputs by
    executing the *clean* code at generation time.

Template ids are the holdout keys for the compositional split: hold out
entire families by listing their ids in the config's `holdout_families`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .spec import ConstSpec, FuncSpec

# ----------------------------------------------------------------------------
# name pools
# ----------------------------------------------------------------------------

NUM_VERBS = ["compute", "apply", "adjust", "scale", "resolve", "settle", "derive"]
NUM_NOUNS = ["fee", "total", "balance", "score", "price", "tax", "credit",
             "margin", "payout", "rating", "bonus", "charge", "surplus"]
TEXT_VERBS = ["normalize", "format", "encode", "tag", "brand"]
TEXT_NOUNS = ["username", "sku", "label", "slug", "code", "handle", "ticket"]
BOOL_NAMES = ["is_eligible", "is_flagged", "qualifies", "exceeds_limit",
              "is_premium", "needs_review", "is_valid_tier"]
LIST_VERBS = ["sum", "tally", "aggregate", "fold", "collect"]
CONST_NUM = ["BASE", "OFFSET", "LIMIT", "FLOOR", "CEILING", "THRESHOLD",
             "MIN_QTY", "FACTOR", "FALLBACK", "STEP", "MARGIN_CAP"]
CONST_TEXT = ["PREFIX", "STATUS_LABEL", "REGION_TAG", "CHANNEL"]
CONST_TABLE = ["RATE_TABLE", "TIER_TABLE", "WEIGHT_TABLE"]
KEYS = ["gold", "silver", "bronze", "basic", "promo", "bulk", "retail", "vip"]


@dataclass
class GenContext:
    """Mutable per-repo context: unique names, constants, rng."""
    rng: random.Random
    const_file: str = "config.py"
    used_names: set = field(default_factory=set)
    consts: list[ConstSpec] = field(default_factory=list)
    const_values: dict[str, object] = field(default_factory=dict)

    def unique(self, candidates: list[str], suffix_pool: list[str] | None = None) -> str:
        self.rng.shuffle(candidates := list(candidates))
        for c in candidates:
            if c not in self.used_names:
                self.used_names.add(c)
                return c
        base = candidates[0]
        i = 2
        while f"{base}_{i}" in self.used_names:
            i += 1
        name = f"{base}_{i}"
        self.used_names.add(name)
        return name

    def fn_name(self, verbs: list[str], nouns: list[str]) -> str:
        cands = [f"{v}_{n}" for v in verbs for n in nouns]
        return self.unique(cands)

    def new_const(self, kind: str) -> str:
        """Create a fresh constant of `kind` in config.py; returns its name."""
        rng = self.rng
        if kind == "num_small":       # 1..9
            pool, val = CONST_NUM, rng.randint(1, 9)
            src = str(val)
        elif kind == "num_mid":       # 10..99
            pool, val = CONST_NUM, rng.randint(10, 99)
            src = str(val)
        elif kind == "num_big":       # 100..500
            pool, val = CONST_NUM, rng.randint(100, 500)
            src = str(val)
        elif kind == "rate":          # 0.05..0.5 two decimals
            pool, val = CONST_NUM, round(rng.uniform(0.05, 0.5), 2)
            src = repr(val)
        elif kind == "text":
            pool, val = CONST_TEXT, rng.choice(["ops", "core", "west", "acct",
                                                "prime", "beta", "north"])
            src = repr(val)
        elif kind == "table":
            pool = CONST_TABLE
            ks = rng.sample(KEYS, k=rng.randint(3, 5))
            val = {k: round(rng.uniform(0.05, 0.6), 2) for k in ks}
            src = repr(val)
        else:
            raise ValueError(kind)
        name = self.unique(list(pool))
        cs = ConstSpec(name=name, file=self.const_file, value_src=src,
                       value_type={"table": "table", "text": "text"}.get(kind, "num"))
        self.consts.append(cs)
        self.const_values[name] = val
        return name


# ----------------------------------------------------------------------------
# leaf templates (no repo calls)
# ----------------------------------------------------------------------------
# Each returns (FuncSpec, input_sampler). input_sampler(rng) -> args tuple that
# exercises the happy path; templates with `raises` also get a bad_sampler.

LeafResult = tuple[FuncSpec, Callable[[random.Random], tuple], Callable | None]


def t_affine(ctx: GenContext, file: str) -> LeafResult:
    a = ctx.new_const("num_small"); b = ctx.new_const("num_mid")
    name = ctx.fn_name(NUM_VERBS, NUM_NOUNS)
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=["num"], out_type="num",
                    body_lines=[f"return x * {a} + {b}"],
                    calls=[], reads=[a, b], template_id="affine")
    return spec, (lambda rng: (rng.randint(1, 40),)), None


def t_clamp(ctx: GenContext, file: str) -> LeafResult:
    lo = ctx.new_const("num_mid"); hi = ctx.new_const("num_big")
    name = ctx.fn_name(["clamp", "bound", "cap"], NUM_NOUNS)
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=["num"], out_type="num",
                    body_lines=[f"if x < {lo}:", f"    return {lo}",
                                f"if x > {hi}:", f"    return {hi}", "return x"],
                    calls=[], reads=[lo, hi], template_id="clamp")
    return spec, (lambda rng: (rng.randint(0, 600),)), None


def t_threshold_flag(ctx: GenContext, file: str) -> LeafResult:
    t = ctx.new_const("num_mid")
    name = ctx.unique(list(BOOL_NAMES))
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=["num"], out_type="bool",
                    body_lines=[f"return x >= {t}"],
                    calls=[], reads=[t], template_id="threshold_flag")
    return spec, (lambda rng: (rng.randint(0, 150),)), None


def t_rate_lookup(ctx: GenContext, file: str) -> LeafResult:
    table = ctx.new_const("table"); dflt = ctx.new_const("rate")
    name = ctx.fn_name(["rate_for", "lookup", "resolve"], ["tier", "kind", "plan"])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["key"], in_types=["key"], out_type="num",
                    body_lines=[f"return {table}.get(key, {dflt})"],
                    calls=[], reads=[table, dflt], template_id="rate_lookup")
    keys = list(ctx.const_values[table].keys()) + ["unknown"]
    return spec, (lambda rng: (rng.choice(keys),)), None


def t_apply_rate(ctx: GenContext, file: str) -> LeafResult:
    name = ctx.fn_name(["apply", "add"], ["tax", "fee", "surcharge", "interest"])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["amount", "rate"], in_types=["num", "num"], out_type="num",
                    body_lines=["return round(amount + amount * rate, 2)"],
                    calls=[], reads=[], template_id="apply_rate")
    return spec, (lambda rng: (rng.randint(10, 400), round(rng.uniform(0.05, 0.5), 2))), None


def t_validate_positive(ctx: GenContext, file: str) -> LeafResult:
    name = ctx.fn_name(["require", "check", "assert"], ["amount", "quantity", "input", "value"])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=["num"], out_type="num",
                    body_lines=["if x <= 0:",
                                f"    raise ValueError(\"{name}: non-positive\")",
                                "return x"],
                    calls=[], reads=[], template_id="validate_positive", raises=True)
    return spec, (lambda rng: (rng.randint(1, 200),)), (lambda rng: (rng.randint(-50, 0),))


def t_discount(ctx: GenContext, file: str) -> LeafResult:
    q = ctx.new_const("num_small"); d = ctx.new_const("rate")
    name = ctx.fn_name(["discount", "settle", "quote"], ["order", "cart", "invoice"])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["price", "qty"], in_types=["num", "num"], out_type="num",
                    body_lines=[f"if qty >= {q}:",
                                f"    return round(price * qty * (1 - {d}), 2)",
                                "return price * qty"],
                    calls=[], reads=[q, d], template_id="discount")
    return spec, (lambda rng: (rng.randint(5, 60), rng.randint(1, 12))), None


def t_safe_div(ctx: GenContext, file: str) -> LeafResult:
    fb = ctx.new_const("num_small")
    name = ctx.fn_name(["ratio", "rate", "split"], ["share", "load", "usage"])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["a", "b"], in_types=["num", "num"], out_type="num",
                    body_lines=["if b == 0:", f"    return {fb}",
                                "return round(a / b, 2)"],
                    calls=[], reads=[fb], template_id="safe_div")
    return spec, (lambda rng: (rng.randint(0, 200), rng.randint(0, 8))), None


def t_list_total(ctx: GenContext, file: str) -> LeafResult:
    t = ctx.new_const("num_mid")
    agg = ctx.rng.choice(["sum", "len"])
    name = ctx.fn_name(LIST_VERBS, ["scores", "amounts", "charges", "entries"])
    if agg == "sum":
        body = [f"return sum(x for x in xs if x >= {t})"]
    else:
        body = [f"return len([x for x in xs if x >= {t}])"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["xs"], in_types=["numlist"], out_type="num",
                    body_lines=body, calls=[], reads=[t], template_id="list_total")
    return spec, (lambda rng: ([rng.randint(0, 120) for _ in range(rng.randint(3, 7))],)), None


def t_normalize_text(ctx: GenContext, file: str) -> LeafResult:
    name = ctx.fn_name(TEXT_VERBS[:1] + ["clean", "canon"], TEXT_NOUNS)
    op = ctx.rng.choice(['.replace("-", "_")', '.replace(" ", "_")'])
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["s"], in_types=["text"], out_type="text",
                    body_lines=[f"return s.strip().lower(){op}"],
                    calls=[], reads=[], template_id="normalize_text")
    pool = ["  Gold-User ", "Promo Code ", " VIP-9 ", "  north region ", "Beta-2 "]
    return spec, (lambda rng: (rng.choice(pool),)), None


def t_prefix_code(ctx: GenContext, file: str) -> LeafResult:
    p = ctx.new_const("text")
    name = ctx.fn_name(["tag", "brand", "stamp"], TEXT_NOUNS)
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["s"], in_types=["text"], out_type="text",
                    body_lines=[f"return {p} + \"-\" + s"],
                    calls=[], reads=[p], template_id="prefix_code")
    pool = ["alpha", "unit_7", "gold_user", "promo"]
    return spec, (lambda rng: (rng.choice(pool),)), None


LEAF_TEMPLATES: dict[str, Callable[[GenContext, str], LeafResult]] = {
    "affine": t_affine,
    "clamp": t_clamp,
    "threshold_flag": t_threshold_flag,
    "rate_lookup": t_rate_lookup,
    "apply_rate": t_apply_rate,
    "validate_positive": t_validate_positive,
    "discount": t_discount,
    "safe_div": t_safe_div,
    "list_total": t_list_total,
    "normalize_text": t_normalize_text,
    "prefix_code": t_prefix_code,
}

# families usable as unary num->num chain links
NUM_UNARY = {"affine", "clamp", "validate_positive"}
TEXT_UNARY = {"normalize_text", "prefix_code"}


# ----------------------------------------------------------------------------
# class template (models.py)
# ----------------------------------------------------------------------------

def t_ledger_class(ctx: GenContext, file: str):
    """A small stateful class with 2 methods; returns (class_name, [FuncSpec])."""
    cname = ctx.unique(["Ledger", "Tally", "Register", "Journal"])
    m_add = FuncSpec(name="add", qualname=f"{cname}.add", file=file, kind="method",
                     params=["self", "amount"], in_types=["any", "num"], out_type="none",
                     body_lines=["self.entries.append(amount)"],
                     calls=[], reads=[], template_id="ledger_add")
    agg = ctx.rng.choice(["sum", "len"])
    m_total = FuncSpec(name="total", qualname=f"{cname}.total", file=file, kind="method",
                       params=["self"], in_types=["any"], out_type="num",
                       body_lines=["return sum(self.entries)" if agg == "sum"
                                   else "return len(self.entries)"],
                       calls=[], reads=[], template_id="ledger_total")
    return cname, [m_add, m_total]


# ----------------------------------------------------------------------------
# composition templates (service.py / serializer.py) — these create the DAG
# ----------------------------------------------------------------------------

def c_chain(ctx: GenContext, file: str, links: list[FuncSpec]) -> tuple[FuncSpec, Callable]:
    """Unary chain over same-type links: g(x) = fN(...f1(x))."""
    assert links
    typ = links[0].in_types[0]
    name = ctx.fn_name(["process", "handle", "run", "finalize", "prepare"],
                       NUM_NOUNS if typ == "num" else TEXT_NOUNS)
    body, var = [], "x"
    for i, ln in enumerate(links):
        nxt = f"v{i}"
        body.append(f"{nxt} = {ln.name}({var})")
        var = nxt
    body.append(f"return {var}")
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=[typ], out_type=links[-1].out_type,
                    body_lines=body, calls=[l.name for l in links], reads=[],
                    template_id="svc_chain")
    if typ == "num":
        sampler = lambda rng: (rng.randint(1, 60),)
    else:
        pool = ["  Gold-User ", "Promo Code ", " VIP-9 ", "beta seat "]
        sampler = lambda rng: (rng.choice(pool),)
    return spec, sampler


def c_route(ctx: GenContext, file: str, flag: FuncSpec, a: FuncSpec,
            b: FuncSpec) -> tuple[FuncSpec, Callable]:
    """g(x) = a(x) if flag(x) else b(x); flag num->bool, a,b num->num."""
    name = ctx.fn_name(["route", "dispatch", "select"], NUM_NOUNS)
    body = [f"if {flag.name}(x):", f"    return {a.name}(x)", f"return {b.name}(x)"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x"], in_types=["num"], out_type="num",
                    body_lines=body, calls=[flag.name, a.name, b.name], reads=[],
                    template_id="svc_route")
    return spec, (lambda rng: (rng.randint(0, 150),))


def c_rate_apply(ctx: GenContext, file: str, lookup: FuncSpec,
                 applier: FuncSpec) -> tuple[FuncSpec, Callable]:
    """g(amount, kind) = applier(amount, lookup(kind))."""
    name = ctx.fn_name(["price", "bill", "invoice", "charge"], ["order", "plan", "account"])
    body = [f"r = {lookup.name}(kind)", f"return {applier.name}(amount, r)"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["amount", "kind"], in_types=["num", "key"], out_type="num",
                    body_lines=body, calls=[lookup.name, applier.name], reads=[],
                    template_id="svc_rate_apply")
    return spec, (lambda rng: (rng.randint(20, 300), rng.choice(KEYS)))


def c_combine(ctx: GenContext, file: str, a: FuncSpec, b: FuncSpec) -> tuple[FuncSpec, Callable]:
    """g(x, y) = a(x) + b(y) (num)."""
    name = ctx.fn_name(["merge", "combine", "pool"], NUM_NOUNS)
    body = [f"return {a.name}(x) + {b.name}(y)"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["x", "y"], in_types=["num", "num"], out_type="num",
                    body_lines=body, calls=[a.name, b.name], reads=[],
                    template_id="svc_combine")
    return spec, (lambda rng: (rng.randint(1, 60), rng.randint(1, 60)))


def c_ledger_service(ctx: GenContext, file: str, cname: str, helper: FuncSpec,
                     ) -> tuple[FuncSpec, Callable]:
    """g(vals) = total of ledger after adding helper(v) for each v."""
    name = ctx.fn_name(["book", "record", "post"], ["batch", "day", "session"])
    body = [f"led = {cname}()",
            "for v in vals:",
            f"    led.add({helper.name}(v))",
            "return led.total()"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=["vals"], in_types=["numlist"], out_type="num",
                    body_lines=body, calls=[cname, f"{cname}.add", f"{cname}.total",
                                            helper.name], reads=[],
                    template_id="svc_ledger")
    return spec, (lambda rng: ([rng.randint(1, 50) for _ in range(rng.randint(2, 5))],))


def c_summarize(ctx: GenContext, file: str, svc: FuncSpec) -> tuple[FuncSpec, Callable]:
    """Serializer: g(...) = f\"LABEL=value\" over a service result."""
    label = ctx.new_const("text")
    name = ctx.fn_name(["summarize", "describe", "render"], ["result", "report", "receipt"])
    args = ", ".join(svc.params)
    body = [f"v = {svc.name}({args})", f"return {label} + \"=\" + str(v)"]
    spec = FuncSpec(name=name, qualname=name, file=file, kind="function",
                    params=list(svc.params), in_types=list(svc.in_types), out_type="text",
                    body_lines=body, calls=[svc.name], reads=[label],
                    template_id="ser_summarize")
    return spec, None  # sampler reused from the wrapped service by the generator
