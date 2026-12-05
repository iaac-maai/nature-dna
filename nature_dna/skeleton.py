"""Skeletonisation of a point cloud into a branching graph.

Method (geodesic level-set skeleton, after Xu et al. 2007 / Verroust & Lazarus 2000):
 1. Build a k-nearest-neighbour graph over the cleaned points.
 2. Compute the geodesic (shortest-path) distance of every point from the base.
 3. Cut the cloud into "slices" of equal geodesic distance. Each connected piece
    of a slice becomes one skeleton node (its centroid).
 4. Link every node to the node of the previous slice it touches most.
 5. Prune short noisy twigs, smooth, and estimate a radius per node.

The result is a rooted tree: for every node we know its position, its parent and radius.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


class Skeleton:
    def __init__(self, pos, parent, radius, point_node, slice_width):
        self.pos = np.asarray(pos, float)          # (M, 3) node positions
        self.parent = np.asarray(parent, int)      # (M,) parent index, -1 for root
        self.radius = np.asarray(radius, float)    # (M,) local radius estimate
        self.point_node = point_node               # (N,) node index of every point (-1 = dropped)
        self.slice_width = slice_width

    @property
    def children(self):
        ch = [[] for _ in range(len(self.pos))]
        for i, p in enumerate(self.parent):
            if p >= 0:
                ch[p].append(i)
        return ch

    @property
    def root(self):
        return int(np.where(self.parent < 0)[0][0])

    def edges(self):
        idx = np.where(self.parent >= 0)[0]
        return np.stack([self.parent[idx], idx], axis=1)


# ------------------------------------------------------------------ graph
def knn_graph(pts, k=10, max_edge_factor=3.0):
    """Symmetric sparse kNN graph; edges much longer than the typical spacing are dropped
    so that separate branches that pass close to each other are not glued together."""
    n = len(pts)
    d, idx = cKDTree(pts).query(pts, k=k + 1)
    d, idx = d[:, 1:], idx[:, 1:]
    limit = max_edge_factor * np.median(d[:, 0])
    rows = np.repeat(np.arange(n), k)
    w = d.ravel()
    m = w <= limit
    g = coo_matrix((w[m] + 1e-12, (rows[m], idx.ravel()[m])), shape=(n, n)).tocsr()
    return g.maximum(g.T).tocsr(), float(np.median(d[:, 0]))


def _bridge_components(g, pts, min_size=10):
    """Connect each stray component (e.g. a branch with a scan gap) to the main one
    by its closest pair of points. Tiny islands are discarded."""
    ncomp, lab = connected_components(g, directed=False)
    if ncomp == 1:
        return g, np.ones(len(pts), bool)
    sizes = np.bincount(lab)
    main = np.argmax(sizes)
    keep = sizes[lab] >= min_size
    g = g.tolil()
    main_idx = np.where(lab == main)[0]
    tree = cKDTree(pts[main_idx])
    for c in np.argsort(-sizes):
        if c == main or sizes[c] < min_size:
            continue
        ci = np.where(lab == c)[0]
        dd, j = tree.query(pts[ci])
        a = ci[np.argmin(dd)]
        b = main_idx[j[np.argmin(dd)]]
        g[a, b] = g[b, a] = dd.min() + 1e-12
    return g.tocsr(), keep


# ------------------------------------------------------------------ skeleton
def extract_skeleton(pts, k=10, slice_factor=2.5, prune_factor=4.0, smooth_iter=2,
                     base_fraction=0.02):
    """Build the skeleton. `slice_factor` x point spacing = slice width.
    `prune_factor` x slice width = shortest twig kept."""
    g, spacing = knn_graph(pts, k)
    g, keep = _bridge_components(g, pts)

    # base = lowest few % of the object (trunk foot / stem attachment)
    z = pts[:, 2]
    height = z.max() - z.min()
    base = np.where((z <= z.min() + base_fraction * height) & keep)[0]
    dist = dijkstra(g, directed=False, indices=base, min_only=True)
    valid = np.isfinite(dist) & keep

    slice_w = slice_factor * spacing
    level = np.full(len(pts), -1)
    level[valid] = np.floor(dist[valid] / slice_w).astype(int)

    # ---- nodes: connected pieces of each slice
    point_node = np.full(len(pts), -1)
    node_level = []
    gc = g.tocoo()
    same = (level[gc.row] == level[gc.col]) & (level[gc.row] >= 0)
    g_same = coo_matrix((np.ones(same.sum()), (gc.row[same], gc.col[same])), shape=g.shape).tocsr()
    _, lab = connected_components(g_same, directed=False)
    valid_idx = np.where(valid)[0]
    uniq, inv = np.unique(lab[valid_idx], return_inverse=True)
    point_node[valid_idx] = inv.ravel()
    m = len(uniq)
    counts = np.bincount(point_node[valid_idx], minlength=m)
    pos = np.zeros((m, 3))
    np.add.at(pos, point_node[valid_idx], pts[valid_idx])
    pos /= counts[:, None]
    node_level = np.zeros(m, int)
    node_level[point_node[valid_idx]] = level[valid_idx]

    # ---- links: vote for parent among touching nodes one level down
    r, c = gc.row, gc.col
    down = (level[r] >= 0) & (level[c] == level[r] - 1)
    pairs = np.stack([point_node[r[down]], point_node[c[down]]], axis=1)
    parent = np.full(m, -1)
    if len(pairs):
        up, cnt = np.unique(pairs, axis=0, return_counts=True)
        order = np.lexsort((-cnt, up[:, 0]))
        up = up[order]
        first = np.r_[True, up[1:, 0] != up[:-1, 0]]
        parent[up[first, 0]] = up[first, 1]

    # root = biggest node at level 0; other orphans hang on the nearest lower node
    lvl0 = np.where(node_level == node_level.min())[0]
    root = lvl0[np.argmax(counts[lvl0])]
    parent[root] = -1
    for i in np.where(parent < 0)[0]:
        if i == root:
            continue
        lower = np.where(node_level < node_level[i])[0]
        if len(lower) == 0:
            lower = np.array([root])
        parent[i] = lower[np.argmin(np.linalg.norm(pos[lower] - pos[i], axis=1))]

    sk = Skeleton(pos, parent, np.zeros(m), point_node, slice_w)
    sk = prune(sk, prune_factor * slice_w)
    smooth(sk, smooth_iter)
    estimate_radius(sk, pts)
    return sk


def _topo_order(parent):
    """Nodes ordered root -> leaves."""
    ch = [[] for _ in parent]
    for i, p in enumerate(parent):
        if p >= 0:
            ch[p].append(i)
    order, stack = [], [int(np.where(parent < 0)[0][0])]
    while stack:
        n = stack.pop()
        order.append(n)
        stack.extend(ch[n])
    return order, ch


def prune(sk, min_len):
    """Remove side twigs shorter than `min_len` (noise, leaves, scan artefacts)."""
    order, ch = _topo_order(sk.parent)
    reach = np.zeros(len(sk.pos))      # longest path from node to a tip
    for n in reversed(order):
        for c in ch[n]:
            reach[n] = max(reach[n], reach[c] + np.linalg.norm(sk.pos[c] - sk.pos[n]))
    removed = np.zeros(len(sk.pos), bool)
    for n in order:
        if removed[n] or len(ch[n]) < 2:
            continue
        lens = [reach[c] + np.linalg.norm(sk.pos[c] - sk.pos[n]) for c in ch[n]]
        best = int(np.argmax(lens))
        for j, c in enumerate(ch[n]):
            if j != best and lens[j] < min_len:
                stack = [c]
                while stack:
                    x = stack.pop()
                    removed[x] = True
                    stack.extend(ch[x])
    keep = np.where(~removed)[0]
    remap = -np.ones(len(sk.pos), int)
    remap[keep] = np.arange(len(keep))
    parent = np.where(sk.parent[keep] >= 0, remap[np.maximum(sk.parent[keep], 0)], -1)
    pn = np.where(sk.point_node >= 0, remap[np.maximum(sk.point_node, 0)], -1)
    pn[sk.point_node < 0] = -1
    return Skeleton(sk.pos[keep], parent, np.zeros(len(keep)), pn, sk.slice_width)


def smooth(sk, iterations=2):
    """Laplacian smoothing of nodes along chains (junctions and tips stay fixed)."""
    ch = sk.children
    for _ in range(iterations):
        new = sk.pos.copy()
        for i, p in enumerate(sk.parent):
            if p >= 0 and len(ch[i]) == 1:
                new[i] = 0.5 * sk.pos[i] + 0.25 * (sk.pos[p] + sk.pos[ch[i][0]])
        sk.pos = new


def estimate_radius(sk, pts):
    """Radius = median distance of a node's points to the local skeleton axis."""
    ch = sk.children
    rad = np.zeros(len(sk.pos))
    order = np.argsort(sk.point_node)
    pn_sorted = sk.point_node[order]
    starts = np.searchsorted(pn_sorted, np.arange(len(sk.pos)))
    ends = np.searchsorted(pn_sorted, np.arange(len(sk.pos)), side="right")
    for i in range(len(sk.pos)):
        p = sk.parent[i]
        a = sk.pos[i] - sk.pos[p] if p >= 0 else (sk.pos[ch[i][0]] - sk.pos[i] if ch[i] else np.array([0, 0, 1.0]))
        a = a / (np.linalg.norm(a) + 1e-12)
        q = pts[order[starts[i]:ends[i]]] - sk.pos[i]
        if len(q) == 0:
            continue
        perp = q - np.outer(q @ a, a)
        rad[i] = np.median(np.linalg.norm(perp, axis=1))
    # fill empty nodes from parent and smooth along the parent chain
    for i in _topo_order(sk.parent)[0]:
        if rad[i] == 0 and sk.parent[i] >= 0:
            rad[i] = rad[sk.parent[i]]
    sk.radius = rad
