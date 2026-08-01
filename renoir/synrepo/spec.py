"""Dataclasses describing a generated repository (the generator's IR).

The emitted source code is the single source of truth for line spans and
graph edges (renoir.synrepo.graph re-derives them via AST); these specs
carry generation-time metadata: template ids, types, expected-value
machinery, and holdout keys.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConstSpec:
    name: str
    file: str
    value_src: str          # python source of the RHS, e.g. "{'gold': 0.2}"
    value_type: str         # num | text | table | key

    @property
    def node_id(self) -> str:
        return f"{self.file}::{self.name}"


@dataclass
class FuncSpec:
    name: str               # bare name ("apply_fee") or method name ("add")
    qualname: str           # "apply_fee" or "Ledger.add"
    file: str
    kind: str               # function | method | test
    params: list[str]
    in_types: list[str]     # per-param: num | text | numlist | key | any
    out_type: str           # num | text | bool | numlist | none
    body_lines: list[str]   # source lines of the body (no def line)
    calls: list[str]        # bare names of repo functions called (direct)
    reads: list[str]        # constant names read
    template_id: str        # family id, e.g. "affine" (holdout key)
    raises: bool = False    # has an unhappy path that raises
    decorator: str | None = None

    @property
    def node_id(self) -> str:
        return f"{self.file}::{self.qualname}"

    def def_line(self) -> str:
        return f"def {self.name}({', '.join(self.params)}):"


@dataclass
class ClassSpec:
    name: str
    file: str
    methods: list[FuncSpec] = field(default_factory=list)


@dataclass
class TestSpec:
    func: FuncSpec                  # kind == "test"
    targets: list[str]              # node ids this test directly exercises
    is_integration: bool = False


@dataclass
class RepoSpec:
    repo_id: str
    seed: int
    files: dict[str, str] = field(default_factory=dict)      # path -> source
    consts: list[ConstSpec] = field(default_factory=list)
    funcs: list[FuncSpec] = field(default_factory=list)      # non-test funcs (incl. methods)
    classes: list[ClassSpec] = field(default_factory=list)
    tests: list[TestSpec] = field(default_factory=list)
    template_families: list[str] = field(default_factory=list)  # for holdout splits
    meta: dict[str, Any] = field(default_factory=dict)
