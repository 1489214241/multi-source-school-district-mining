"""Run the pinned ICML authors' estimator in its compatible Python 3.8 environment."""
import json
import os
from pathlib import Path
import sys
import warnings


def run(upstream, job, result):
    repo = Path(__file__).resolve().parents[1]

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode = str(args[1])
        if p == result or (p == job and not any(c in mode for c in "wa+x")):
            return
        if repo in p.parents or "gold" in (s.lower() for s in p.parts):
            raise PermissionError("Set-Tree worker may read only its prepared job and installed libraries: " + str(p))

    sys.dont_write_bytecode = True
    sys.addaudithook(audit)
    sys.path.insert(0, str(upstream))
    import numpy as np
    from scipy.special import expit
    from settree import GradientBoostedSetTreeClassifier, SetDataset, OPERATIONS_BASIC
    from settree.gbest_losses import BinomialDeviance

    with np.load(job, allow_pickle=False) as data:
        x, n, y, groups = (data[k] for k in ("train", "train_n", "y", "groups"))
        target, target_n = data["predict"], data["predict_n"]
    pos, neg, weights = [], [], []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        p, m = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) and len(m):
            pos.extend(np.repeat(p, len(m)))
            neg.extend(np.tile(m, len(p)))
            weights.extend([0.5 * len(idx) / (len(p) * len(m))] * (len(p) * len(m)))
    pos, neg = np.asarray(pos, dtype=int), np.asarray(neg, dtype=int)
    weights = np.asarray(weights)

    class GroupLoss(BinomialDeviance):
        """Logistic membership loss plus positive-vs-negative pairs within each query."""
        def __call__(self, y, raw_predictions, sample_weight=None):
            s = raw_predictions.ravel()
            return super().__call__(y, s, sample_weight) + 2 * np.sum(weights * np.logaddexp(0, s[neg] - s[pos])) / len(y)

        def negative_gradient(self, y, raw_predictions, **kwargs):
            s = raw_predictions.ravel()
            r = y - expit(s)
            t = expit(s[neg] - s[pos])
            np.add.at(r, pos, weights * t)
            np.add.at(r, neg, -weights * t)
            self.curvature = weights * t * (1 - t)
            return r

        def _update_terminal_region(self, tree, terminal_regions, leaf, X_set, y, residual, raw_predictions, sample_weight):
            inside = terminal_regions == leaf
            p = expit(raw_predictions[inside])
            # Pairs in the same leaf are invariant under a common leaf update.
            h = np.sum(p * (1 - p)) + self.curvature[inside[pos] ^ inside[neg]].sum()
            tree.leafs[leaf].value = residual[inside].sum() / h if h > 1e-12 else 0.0

    class GroupSetTree(GradientBoostedSetTreeClassifier):
        def _check_params(self):
            super()._check_params()
            self.loss_ = GroupLoss(self.n_classes_)

    def dataset(a, lens):
        return SetDataset(records=[v[:int(size)] for v, size in zip(a, lens)])

    predictions = {}
    attention = {}
    for arm, cls in (("author", GradientBoostedSetTreeClassifier), ("group", GroupSetTree)):
        np.random.seed(117)
        model = cls(n_estimators=16, learning_rate=0.12, max_depth=3, min_samples_split=8,
                    min_samples_leaf=4, random_state=117, operations=OPERATIONS_BASIC, init="zero",
                    use_attention_set=True, use_attention_set_comp=True, attention_set_limit=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DeprecationWarning)
            model.fit(dataset(x, n), y)
            predictions[arm] = model.decision_function(dataset(target, target_n))
        nodes = [t.tree_ for t in model.estimators_.ravel()]
        subsets = 0
        while nodes:
            node = nodes.pop()
            if hasattr(node, "left"):
                subsets += int(bool(node.use_attention_set))
                nodes.extend((node.left, node.right))
        attention[arm] = subsets
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Nonfinite Set-Tree predictions")
    np.savez(result, **predictions, attention=json.dumps(attention), pairs=len(pos))


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
