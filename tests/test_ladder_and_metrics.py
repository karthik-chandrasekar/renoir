"""Repair-loop machinery, splice guards, metric accounting."""
from renoir.synrepo.generator import GenConfig
from renoir.synrepo.episodes import build_episodes
from renoir.synrepo.graph import RepoGraph
from renoir.data.serialize import get_tokenizer
from renoir.modeling.backbone import BackboneConfig, build_backbone
from renoir.repair.loop import LoopConfig, run_episode, _apply_block_edits
from renoir.eval.metrics import score_episode, changed_nodes_between
from renoir.eval.staticcheck import check_repo

SMALL = GenConfig(n_leaf=(2, 3), n_service=(1, 1), p_serializer=0.0,
                  p_class=0.0)


def test_oracle_touches_only_truth():
    eps, _ = build_episodes(SMALL, seeds=list(range(300, 306)), per_repo=1)
    ep = eps[0]
    tok = get_tokenizer("byte")
    model = build_backbone(BackboneConfig(kind="tiny", max_len=8192), tok)
    cfg = LoopConfig(arm="f_oracle", max_rounds=1, decode_steps=2,
                     max_len=6000, device="cpu")
    r = run_episode(ep, cfg, model, tok)
    m = score_episode(ep, r)
    assert m.loc_hit1 and m.n_unsupported == 0


def test_syntax_guard_rejects_garbage():
    eps, _ = build_episodes(SMALL, seeds=[301], per_repo=1)
    ep = eps[0]
    g = RepoGraph.from_files(ep.files_bug)
    nid = ep.changed_nodes[0]
    files2, rej = _apply_block_edits(g, ep.files_bug, {nid: "def broken(:::"})
    assert rej == 1 and files2 == ep.files_bug


def test_changed_nodes_and_staticcheck():
    eps, _ = build_episodes(SMALL, seeds=[302], per_repo=1)
    ep = eps[0]
    ch = changed_nodes_between(ep.files_clean, ep.files_bug)
    assert set(ep.changed_nodes) <= set(ch)
    assert check_repo(ep.files_clean) == []
