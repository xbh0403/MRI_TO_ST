"""Allen CCFv3 structure hierarchy (structure graph 1) and a hierarchical region-mean lookup.

Used by the AP-block region-identity baseline: a held-out voxel is predicted by the training
mean of its own annotation structure; a structure with no training voxels falls back to its
nearest ancestor that has training voxels (an ancestor's mean pools every training voxel whose
structure lies below it); ids absent from the graph fall back to the global training mean.

The graph JSON is the Allen API download
http://api.brain-map.org/api/v2/structure_graph_download/1.json, cached under
data/external/ccfv3_native/. Ids are plain Python ints, so large CCFv3 ids (> 2**24,
e.g. 614454277) are kept exactly.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

from modeling.shared.config import CCFV3_NATIVE_DIR

STRUCTURE_GRAPH_URL = "http://api.brain-map.org/api/v2/structure_graph_download/1.json"
STRUCTURE_GRAPH_JSON = CCFV3_NATIVE_DIR / "structure_graph_1.json"
GLOBAL_LEVEL = -1          # fallback level reported for ids that are not in the graph


def fetch_structure_graph(path: Path = STRUCTURE_GRAPH_JSON, url: str = STRUCTURE_GRAPH_URL) -> Path:
    """Download the structure graph to ``path`` unless it is already there."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.part")
        with urllib.request.urlopen(url, timeout=120) as resp:
            tmp.write_bytes(resp.read())
        json.loads(tmp.read_text())                     # refuse a truncated download
        tmp.replace(path)
    return path


def parent_map(graph: dict) -> dict[int, int | None]:
    """structure id -> parent id (None for the root) from a structure-graph JSON document."""
    parents: dict[int, int | None] = {}
    stack = [(node, None) for node in graph["msg"]]
    while stack:
        node, parent = stack.pop()
        sid = int(node["id"])
        if sid in parents:
            raise ValueError(f"structure id {sid} appears twice in the graph")
        parents[sid] = parent
        stack.extend((child, sid) for child in node.get("children", []))
    return parents


def load_parent_map(path: Path = STRUCTURE_GRAPH_JSON) -> dict[int, int | None]:
    return parent_map(json.loads(Path(path).read_text()))


def ancestors(sid: int, parents: dict[int, int | None]) -> list[int]:
    """[sid, parent, grandparent, ..., root]; [] when sid is not in the graph."""
    chain, cur = [], int(sid)
    if cur not in parents:
        return chain
    while cur is not None:
        chain.append(cur)
        cur = parents[cur]
        if len(chain) > len(parents):
            raise ValueError(f"cycle in the structure graph at {sid}")
    return chain


def hierarchical_region_means(labels_train, y_train, labels_test, parents):
    """Predict each test voxel by the training mean of its structure or nearest populated ancestor.

    labels_train (n_tr,), y_train (n_tr,) or (n_tr, G), labels_test (n_te,) integer structure ids.
    Returns (pred (n_te,) or (n_te, G) float32, level (n_te,) int, lookup) where level is the
    number of steps up the hierarchy that were needed (0 = own structure) or GLOBAL_LEVEL for ids
    not in the graph (predicted by the global training mean), and lookup maps each distinct test
    id to (structure id used or None, level).
    """
    labels_train = np.asarray(labels_train, dtype=np.int64)
    labels_test = np.asarray(labels_test, dtype=np.int64)
    y = np.asarray(y_train, dtype=np.float64)
    squeeze = y.ndim == 1
    y = y.reshape(len(y), -1)
    if len(y) != len(labels_train):
        raise ValueError("labels_train and y_train lengths differ")
    if len(y) == 0:
        raise ValueError("no training voxels")
    # per-structure sums/counts, then pooled into every ancestor (descendant aggregation)
    uniq, inv = np.unique(labels_train, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    sums = np.stack([np.bincount(inv, weights=y[:, g], minlength=len(uniq))
                     for g in range(y.shape[1])], axis=1)
    agg_sum: dict[int, np.ndarray] = {}
    agg_cnt: dict[int, float] = {}
    for sid, c, s in zip(uniq.tolist(), cnt, sums):
        for anc in ancestors(sid, parents):
            agg_cnt[anc] = agg_cnt.get(anc, 0.0) + c
            agg_sum[anc] = agg_sum.get(anc, 0.0) + s
    global_mean = y.mean(axis=0)
    t_uniq, t_inv = np.unique(labels_test, return_inverse=True)
    t_pred = np.empty((len(t_uniq), y.shape[1]), dtype=np.float64)
    t_level = np.empty(len(t_uniq), dtype=np.int64)
    lookup: dict[int, tuple[int | None, int]] = {}
    for i, sid in enumerate(t_uniq.tolist()):
        used, level = None, GLOBAL_LEVEL
        for step, anc in enumerate(ancestors(sid, parents)):
            if agg_cnt.get(anc, 0.0) > 0:
                used, level = anc, step
                break
        t_pred[i] = global_mean if used is None else agg_sum[used] / agg_cnt[used]
        t_level[i] = level
        lookup[int(sid)] = (used, int(level))
    pred = t_pred[t_inv].astype(np.float32)
    return (pred[:, 0] if squeeze else pred), t_level[t_inv], lookup
