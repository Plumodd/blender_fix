"""Choose removable knee diagonals without changing vertex identities.

The caller owns the mesh and filters protected edges (UVs, materials, sharp
edges, custom normals and shape keys). This module uses only mesh geometry.
"""

from collections import Counter, defaultdict

import numpy as np


def _candidates(triangles, permitted):
    """Find consistently wound, manifold triangle pairs and patch valences."""
    incident = defaultdict(list)
    for face, (a, b, c) in enumerate(triangles.tolist()):
        for start, end, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            edge = (min(start, end), max(start, end))
            incident[edge].append((face, start, end, opposite))

    degree = Counter()
    boundary = set()
    pairs = []
    for edge, neighbors in incident.items():
        degree.update(edge)
        if len(neighbors) != 2:
            boundary.update(edge)
            continue
        if edge not in permitted:
            continue
        first, a, b, c = neighbors[0]
        second, x, y, d = neighbors[1]
        if (a, b) != (y, x) or len({a, b, c, d}) != 4:
            continue
        # Ordered outer corners. The existing diagonal always joins 0 and 2.
        pairs.append((edge, (first, second), (a, d, b, c)))
    return pairs, degree, boundary


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _quality(corners, axis):
    """Score both triangulations and how closely opposite edges follow the leg."""
    edges = np.roll(corners, -1, axis=1) - corners
    directions = _unit(edges)
    following = np.roll(directions, -1, axis=1)
    normals = _unit(np.cross(directions, following))
    source = _dot(normals[:, 0], normals[:, 2])
    alternate = _dot(normals[:, 1], normals[:, 3])
    skew = np.abs(_dot(directions, following))
    # Checking both diagonals rejects folds, concave corners and zero-area
    # triangles. The existing seam must already be reasonably flat.
    valid = ((source > np.cos(.50)) & (alternate > np.cos(.65))
             & (skew.max(axis=1) < np.sin(.80)))
    distortion = (.43 * skew.mean(axis=1) + .28 * skew.max(axis=1)
                  + .18 * (1 - source) + .11 * (1 - alternate))

    # One opposite pair should run axially, the other around the knee.
    # Taking the better of the two assignments makes winding irrelevant.
    projection = (directions @ axis) ** 2
    error = (projection[:, ::2] + 1 - projection[:, 1::2]).mean(axis=1)
    alignment = np.minimum(error, 2 - error)
    return valid, distortion + .48 * alignment, alignment


def _match(ordered, faces, benefit, degree, boundary):
    """Greedy pairing, then local swaps that favor four-valent interior vertices."""
    occupied = {}
    choices = defaultdict(list)

    def take(edge):
        for face in faces[edge]:
            occupied[face] = edge
        degree.subtract(edge)

    def release(edge):
        for face in faces[edge]:
            del occupied[face]
        degree.update(edge)

    for edge in ordered:
        a, b = faces[edge]
        choices[a].append(edge)
        choices[b].append(edge)
        if a not in occupied and b not in occupied:
            take(edge)

    def merit(edges):
        # Boundary vertices may have more neighbors outside the supplied patch.
        cuts = Counter(vertex for edge in edges for vertex in edge)
        improvement = sum(abs(degree[v] - 4) - abs(degree[v] - n - 4)
                          for v, n in cuts.items() if v not in boundary)
        return sum(benefit[edge] for edge in edges) + .22 * improvement

    def available(face, old):
        return [edge for edge in choices[face] if edge != old
                and all(f not in occupied for f in faces[edge])]

    for _ in range(5):
        changed = False
        for old in dict.fromkeys(occupied.values()):
            release(old)
            left, right = (available(face, old) for face in faces[old])
            # Either replace one diagonal, or use two disjoint alternatives
            # to absorb a pair of previously unmatched triangles.
            options = [(old,)] + [(edge,) for edge in left + right]
            options.extend((a, b) for a in left for b in right
                           if len(set(faces[a] + faces[b])) == 4)
            best = max(options, key=merit)
            for edge in best:
                take(edge)
            changed |= best != (old,)
        if not changed:
            break
    return list(dict.fromkeys(occupied.values()))


def diagonals(points, triangles, axis, permitted):
    """Return disjoint triangle pairings as sorted global vertex index pairs.

    points are world-space XYZ. triangles contain global indices for one leg,
    including any overlaid clothing layers. axis points from ankle to hip.
    permitted is a set of (smaller index, larger index) edges safe to dissolve.
    Vertices with identical coordinates but different indices remain separate.
    """
    triangles = np.asarray(triangles)
    if not permitted or triangles.ndim != 2 or len(triangles) < 2:
        return []
    points = np.asarray(points)
    axis = np.asarray(axis, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or triangles.shape[1] != 3
            or triangles.dtype.kind not in "iu" or triangles.min() < 0
            or triangles.max() >= len(points) or axis.shape != (3,)):
        return []
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length == 0:
        return []
    pairs, degree, boundary = _candidates(triangles, permitted)
    if not pairs:
        return []
    corners = points[[pair[2] for pair in pairs]].astype(float, copy=False)
    if not np.isfinite(corners).all():
        return []
    valid, cost, alignment = _quality(corners, axis / length)

    # Use position rather than vertex or face numbers to resolve ties on
    # coincident clothing layers, even when their index order is different.
    def rank(i):
        ends = sorted((tuple(corners[i, 0, ::-1]), tuple(corners[i, 2, ::-1])))
        return round(float(cost[i]), 12), ends

    faces, benefit = {}, {}
    for i in sorted(np.flatnonzero(valid), key=rank):
        edge, pair, _ = pairs[i]
        faces[edge] = pair
        benefit[edge] = 1.20 - cost[i] - (.30 if alignment[i] >= .20 else 0.)
    return _match(list(faces), faces, benefit, degree, boundary)
