"""Bug-episode construction: mutate, execute, keep only killed mutants.

An Episode is the unit of Exp2: a mutated repo, the exact injected fault
region (ground truth), and the baseline execution evidence (failing tests,
failure class). Split hygiene: repos (seeds), template families, and
operator classes can each be held out via the config.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..utils import rng_from
from .generator import GenConfig, generate_repo
from .graph import RepoGraph
from .harness import ExecResult, classify_failure, run_repo
from .mutations import ALL_OPS, inject


@dataclass
class Episode:
    episode_id: str
    repo_id: str
    seed: int
    op: str
    changed_nodes: list[str]
    files_clean: dict[str, str]
    files_bug: dict[str, str]
    failing_tests: list[str]
    passing_tests: list[str]
    failure_type: str
    cross_file: bool
    multi_node: bool
    template_families: list[str]
    meta: dict = field(default_factory=dict)


def build_episodes(gen_cfg: GenConfig, seeds: list[int],
                   allowed_ops: list[str] | None = None,
                   per_repo: int = 2, salt: str = "episodes",
                   timeout: int = 45) -> tuple[list[Episode], dict]:
    ops = allowed_ops or ALL_OPS
    episodes: list[Episode] = []
    stats = {"repos": 0, "clean_fail": 0, "not_killed": 0, "no_mutation": 0,
             "kept": 0, "by_op": {}, "by_failure": {}}
    for seed in seeds:
        repo = generate_repo(gen_cfg, seed)
        clean = run_repo(repo.files, timeout=timeout)
        stats["repos"] += 1
        if not clean.ok:
            stats["clean_fail"] += 1
            continue
        graph = RepoGraph.from_files(repo.files)
        made = 0
        for k in range(per_repo * 4):           # attempts budget
            if made >= per_repo:
                break
            rng = rng_from(salt, seed, k)
            mut = inject(graph, repo.files, rng, allowed_ops=ops)
            if mut is None:
                stats["no_mutation"] += 1
                continue
            res = run_repo(mut.files, timeout=timeout)
            if res.global_timeout or not res.failing:
                stats["not_killed"] += 1
                continue
            ftype = classify_failure(res)
            ep = Episode(
                episode_id=f"{repo.repo_id}_m{made}_{mut.op}",
                repo_id=repo.repo_id, seed=seed, op=mut.op,
                changed_nodes=mut.changed_nodes,
                files_clean=repo.files, files_bug=mut.files,
                failing_tests=sorted(res.failing_names()),
                passing_tests=sorted(res.passing_names()),
                failure_type=ftype,
                cross_file=mut.cross_file, multi_node=mut.multi_node,
                template_families=repo.template_families,
                meta={"mutation_meta": mut.meta,
                      "n_tests": len(res.tests)})
            episodes.append(ep)
            made += 1
            stats["kept"] += 1
            stats["by_op"][mut.op] = stats["by_op"].get(mut.op, 0) + 1
            stats["by_failure"][ftype] = stats["by_failure"].get(ftype, 0) + 1
    return episodes, stats


def episode_exec(ep: Episode, files: dict[str, str] | None = None,
                 timeout: int = 45) -> ExecResult:
    """Run an episode's current repo state (defaults to the buggy state)."""
    return run_repo(files or ep.files_bug, timeout=timeout)
