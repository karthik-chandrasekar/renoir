"""Learned localization scorer — policy arm (e).

Logistic regression (or a tiny MLP) over the same evidence features the
heuristic uses, trained on injected-fault labels from *train* operator
classes and repos, evaluated on held-out operators/repos. Its job in the
ladder is to close part of the (d) -> (f) oracle gap, especially the cases
the fixed-weight heuristic provably cannot resolve (e.g., const-vs-reader).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..synrepo.episodes import Episode
from ..synrepo.graph import RepoGraph
from ..synrepo.harness import run_repo
from .features import FEATURE_NAMES, compute_features


@dataclass
class ScorerData:
    X: np.ndarray
    y: np.ndarray
    groups: list[str]        # episode_id per row
    node_ids: list[str]


def episodes_to_xy(episodes: list[Episode], timeout: int = 45) -> ScorerData:
    X, y, groups, node_ids = [], [], [], []
    for ep in episodes:
        graph = RepoGraph.from_files(ep.files_bug)
        res = run_repo(ep.files_bug, timeout=timeout)
        feats = compute_features(graph, res)
        truth = set(ep.changed_nodes)
        for nid, f in feats.items():
            X.append(f.vector())
            y.append(1 if nid in truth else 0)
            groups.append(ep.episode_id)
            node_ids.append(nid)
    return ScorerData(np.asarray(X, dtype=np.float64),
                      np.asarray(y, dtype=np.int64), groups, node_ids)


class LearnedScorer:
    def __init__(self, kind: str = "logreg", seed: int = 0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if kind == "logreg":
            self.model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=seed))
        elif kind == "mlp":
            self.model = make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(32,), max_iter=1500,
                              random_state=seed))
        else:
            raise ValueError(kind)
        self.kind = kind

    def fit(self, data: ScorerData) -> "LearnedScorer":
        self.model.fit(data.X, data.y)
        return self

    def score_nodes(self, graph: RepoGraph, res,
                    changed_last_round: set[str] | None = None) -> dict[str, float]:
        feats = compute_features(graph, res, changed_last_round)
        ids = list(feats)
        X = np.asarray([feats[i].vector() for i in ids], dtype=np.float64)
        p = self.model.predict_proba(X)[:, 1]
        return dict(zip(ids, p.tolist()))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"kind": self.kind, "model": self.model,
                         "features": FEATURE_NAMES}, f)

    @classmethod
    def load(cls, path: str | Path) -> "LearnedScorer":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        inst = cls.__new__(cls)
        inst.model = obj["model"]
        inst.kind = obj["kind"]
        return inst
