"""Scores the trained tree models with NumPy alone.

Training uses scikit-learn and XGBoost. Running the twin does not need them: the trees are stored as
plain arrays, so the server stays small and the same code can run inside a web browser. Tests check
that both scorers match the original libraries.
"""
import json

import numpy as np


class _Trees:
    def __init__(self, feat, thr, kids, value, default_left=None):
        self.feat, self.thr, self.kids, self.value = feat, thr, kids, value
        self.default_left = default_left
        self.rows = np.arange(len(feat))
        self.levels = self._depth()

    def _depth(self):
        node, depth = [np.zeros(len(self.feat), int)], 0
        while True:                         # leaves point to themselves, so stop when nothing moves
            nxt = [self.kids[self.rows, n, s] for n in node for s in (0, 1)]
            if all((a == b).all() for n, a, b in zip(node, nxt[::2], nxt[1::2])
                   for a, b in ((a, n), (b, n))) or depth > 12:
                return depth
            node, depth = nxt, depth + 1

    def leaves(self, x, right):
        node = np.zeros(len(self.rows), int)
        for _ in range(self.levels):
            f = self.feat[self.rows, node]
            go = right(x[f], self.thr[self.rows, node])
            if self.default_left is not None:
                go = np.where(np.isnan(x[f]), ~self.default_left[self.rows, node], go)
            node = self.kids[self.rows, node, go.astype(int)]
        return self.value[self.rows, node]


def _pad(trees, n):
    """trees: list of (feature, threshold, left, right, value); leaves have left < 0."""
    k = len(trees)
    feat, thr = np.zeros((k, n), np.int16), np.zeros((k, n))
    kids, value = np.zeros((k, n, 2), np.int16), np.zeros((k, n))
    for i, (f, t, a, b, v) in enumerate(trees):
        m, leaf, ids = len(f), a < 0, np.arange(len(f))
        feat[i, :m], thr[i, :m] = np.where(leaf, 0, f), np.where(leaf, 0, t)
        kids[i, :m, 0], kids[i, :m, 1] = np.where(leaf, ids, a), np.where(leaf, ids, b)
        value[i, :m] = v
    return feat, thr, kids, value


class IsolationScorer:
    """Same value as `-IsolationForest.score_samples` for one sample."""

    def __init__(self, arrays):
        self.t = _Trees(*(arrays[k] for k in ("forest_feat", "forest_thr", "forest_kids", "forest_value")))
        self.norm = float(arrays["forest_norm"])

    @staticmethod
    def export(forest):
        from sklearn.ensemble._iforest import _average_path_length
        trees = []
        for e in forest.estimators_:
            t = e.tree_
            depth = np.zeros(t.node_count)
            for a in np.flatnonzero(t.children_left >= 0):
                depth[[t.children_left[a], t.children_right[a]]] = depth[a] + 1
            leaf = t.children_left < 0
            path = np.where(leaf, depth + _average_path_length(t.n_node_samples), 0)
            trees.append((t.feature, t.threshold, t.children_left, t.children_right, path))
        f, h, k, v = _pad(trees, max(len(t[0]) for t in trees))
        return dict(forest_feat=f, forest_thr=h, forest_kids=k, forest_value=v,
                    forest_norm=np.array(len(trees) * _average_path_length([forest.max_samples_])[0]))

    def score(self, x):
        return 2 ** (-self.t.leaves(np.asarray(x, np.float32), np.greater).sum() / self.norm)


class DiagnosisScorer:
    """Class probabilities of the XGBoost classifier, read from its own JSON file."""

    def __init__(self, text):
        m = json.loads(text)["learner"]
        model = m["gradient_booster"]["model"]
        self.classes = np.array(model["tree_info"])
        n_class = int(m["learner_model_param"]["num_class"])
        base = np.array(json.loads(m["learner_model_param"]["base_score"]), float).ravel()
        self.base = np.broadcast_to(base, n_class)
        trees = [tuple(np.array(t[k]) for k in ("split_indices", "split_conditions", "left_children", "right_children",
                                                "split_conditions")) for t in model["trees"]]
        n = max(len(t[0]) for t in trees)
        left = np.zeros((len(trees), n), bool)
        for i, t in enumerate(model["trees"]):
            left[i, :len(t["default_left"])] = np.array(t["default_left"], bool)
        feat, thr, kids, value = _pad(trees, n)
        self.t = _Trees(feat, thr.astype(np.float32), kids, value, left)

    def predict(self, x):
        s = self.base + np.bincount(self.classes, self.t.leaves(np.asarray(x, np.float32), np.greater_equal),
                                    len(self.base))
        p = np.exp(s - s.max())
        return p / p.sum()
