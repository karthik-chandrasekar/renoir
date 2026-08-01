"""SynRepo invariants: clean repos pass, mutants are killable, graphs resolve."""
from renoir.synrepo.generator import GenConfig, generate_repo
from renoir.synrepo.graph import RepoGraph
from renoir.synrepo.harness import run_repo, classify_failure
from renoir.synrepo.episodes import build_episodes


def test_clean_repos_pass():
    for seed in range(6):
        r = generate_repo(GenConfig(), seed)
        assert run_repo(r.files, timeout=30).ok, f"seed {seed} clean repo fails"


def test_graph_edges_exist():
    r = generate_repo(GenConfig(), 3)
    g = RepoGraph.from_files(r.files)
    types = {t for _, _, t in g.edges}
    assert "CALLS" in types and "TESTS" in types and "READS" in types
    assert any(n.kind == "const" for n in g.nodes.values())


def test_mutants_killed_and_labeled():
    eps, stats = build_episodes(GenConfig(), seeds=list(range(3)), per_repo=1)
    assert stats["kept"] >= 2
    for ep in eps:
        assert ep.failing_tests and ep.changed_nodes
        assert ep.failure_type in ("assertion", "exception", "signature",
                                   "syntax", "timeout")


def test_frame_mapping():
    eps, _ = build_episodes(GenConfig(), seeds=[11, 12, 13], per_repo=1)
    ep = eps[0]
    g = RepoGraph.from_files(ep.files_bug)
    res = run_repo(ep.files_bug)
    assert res.failing
    assert classify_failure(res) == ep.failure_type
