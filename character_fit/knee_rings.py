"""Search existing triangle edges for two knee rings split by one UV seam.

Only NumPy and the standard library. No source indices, body dimensions or
labels are hard-coded. All indices in results refer to the caller's arrays.
"""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush, nsmallest

import numpy as np


def _components(points, faces, knee, axis, length):
    # Leave padding above/below the requested cuts, and isolate each actual
    # mesh component before grouping coincident positions. Different clothing
    # layers often occupy exactly the same XYZ positions.
    relative = (points[faces].mean(axis=1) - knee) / length
    height = relative @ axis
    radius = np.linalg.norm(relative - height[:, None] * axis, axis=1)
    selected = np.flatnonzero((height > -.63) & (height < .45) & (radius < .33))
    incidence = defaultdict(list)
    for i in selected:
        a, b, c = faces[i]
        for x, y in ((a, b), (b, c), (c, a)):
            incidence[min(x, y), max(x, y)].append(i)
    adjacency = defaultdict(set)
    for linked in incidence.values():
        if len(linked) == 2:
            i, j = linked
            adjacency[i].add(j)
            adjacency[j].add(i)
    pending = set(selected)
    while pending:
        seed = pending.pop()
        reached = {seed}
        stack = [seed]
        while stack:
            node = stack.pop()
            fresh = adjacency[node] & pending
            pending -= fresh
            reached |= fresh
            stack.extend(fresh)
        ids = np.array(sorted(reached))
        if len(ids) >= 24 and height[ids].min() < -.05 and height[ids].max() > .06:
            yield ids


def _edges(faces):
    result = defaultdict(list)
    for i, (a, b, c) in enumerate(faces.tolist()):
        for x, y in ((a, b), (b, c), (c, a)):
            result[min(x, y), max(x, y)].append(i)
    return result


def _rings(local, edges, axis):
    """Walk in a single angular direction from one lip of the seam to the other."""
    transverse = np.cross([0., 1., 0.], axis)
    if np.linalg.norm(transverse) <= 1.e-6:
        transverse = np.cross([1., 0., 0.], axis)
    transverse /= np.linalg.norm(transverse)
    angle = np.arctan2(local @ np.cross(axis, transverse), local @ transverse)
    height = local @ axis
    rim = {v for e, linked in edges.items() if len(linked) == 1 for v in e}
    coincident = defaultdict(list)
    for v in sorted(rim):
        coincident[tuple(np.round(local[v], 6))].append(v)
    forward = defaultdict(list)
    for (a, b), linked in edges.items():
        if len(linked) != 2:
            continue
        step = (angle[b] - angle[a] + np.pi) % (2 * np.pi) - np.pi
        if step < 0:
            a, b, step = b, a, -step
        if not .01 < step < 1.2:
            continue
        distance = np.linalg.norm(local[a] - local[b])
        if distance > 1.e-8:
            slope = (height[b] - height[a]) / distance
            forward[a].append((b, step, distance, slope))
    for twins in coincident.values():
        if len(twins) != 2:
            continue
        for start, stop in (twins, twins[::-1]):
            target = height[start]
            if not -.50 < target < .37:
                continue
            queue = [(0., start, (start,), 0.)]
            visited = set()
            while queue:
                cost, node, path, turn = heappop(queue)
                if node in visited:
                    continue
                visited.add(node)
                if node == stop:
                    if abs(turn - 2*np.pi) < .001 and len(path) >= 7:
                        ids = np.array(path)
                        z = height[ids]
                        yield ids, float(np.median(z)), float(np.ptp(z)), cost
                    break
                for n, da, distance, slope in forward[node]:
                    if n in visited or (n in rim and n != stop):
                        continue
                    dz = height[n] - target
                    if abs(dz) > .105 or turn + da > 2*np.pi + .001:
                        continue
                    weight = distance * (1. + 8.*slope**2 + (dz/.03)**2)
                    heappush(queue, (cost + weight, n, path + (n,), turn + da))


def _strip(faces, local, edges, lower, upper):
    cuts = {tuple(sorted((a, b))) for path in (lower, upper)
            for a, b in zip(path, path[1:])}
    adjacency = defaultdict(set)
    for edge, linked in edges.items():
        if edge not in cuts and len(linked) == 2:
            a, b = linked
            adjacency[a].add(b)
            adjacency[b].add(a)
    # Only two components can touch the first edge. Only one should touch
    # all of both rings. Check for holes and require identical seam chains.
    for first in edges[tuple(sorted(lower[:2]))]:
        reached = {first}
        queue = [first]
        while queue:
            fresh = adjacency[queue.pop()] - reached
            reached |= fresh
            queue.extend(fresh)
        ids = np.array(sorted(reached))
        patch = faces[ids]
        links = _edges(patch)
        if len(np.unique(patch)) - len(links) + len(patch) != 1:
            continue
        if any(len(inc) > 2 for inc in links.values()):
            continue
        rim = {edge for edge, inc in links.items() if len(inc) == 1}
        if not cuts <= rim:
            continue
        residual = rim - cuts
        along = defaultdict(set)
        for a, b in residual:
            along[a].add(b)
            along[b].add(a)
        seams = []
        for end in (0, -1):
            chain = [lower[end]]
            while chain[-1] != upper[end]:
                options = along[chain[-1]] - set(chain)
                if len(options) != 1:
                    break
                chain.append(options.pop())
            if chain[-1] == upper[end]:
                seams.append(np.array(chain))
        if len(seams) != 2 or len(seams[0]) != len(seams[1]):
            continue
        a, b = seams
        if (len(residual) == 2*(len(a)-1) and not set(a) & set(b)
                and np.max(np.linalg.norm(local[a] - local[b], axis=1)) < 2.e-6):
            return ids, a, b
    return None


def find_patch(points, triangles, hip, knee, ankle, *, lower_target=-.29,
               upper_target=.13, require_equal=False):
    """Select a strip in one material. Returns None if no verified strip exists.

    points (N,3) and landmarks are world space. triangles (K,3) contains
    global vertex indices. Targets use fractions of the shorter limb segment.
    Return (face_ids, lower, upper, seam_a, seam_b). face_ids index the supplied
    triangles. Both transverse paths advance in the same direction, include
    both seam vertices and have len(path)-1 edges. Seam paths include both
    endpoints, running from lower to upper. Never weld the two UV sides.
    """
    points = np.asarray(points, dtype=float)
    faces = np.asarray(triangles, dtype=int)
    hip, knee, ankle = (np.asarray(x, dtype=float) for x in (hip, knee, ankle))
    axis = hip - ankle
    length = min(np.linalg.norm(hip - knee), np.linalg.norm(knee - ankle))
    if (not len(faces) or length <= 1.e-8 or np.linalg.norm(axis) <= 1.e-8
            or not np.isfinite(length) or not np.isfinite([hip, knee, ankle]).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0
            or faces.max() >= len(points) or not np.isfinite(points[faces]).all()):
        return None
    axis /= np.linalg.norm(axis)
    best = None
    for face_ids in _components(points, faces, knee, axis, length):
        verts, compact = np.unique(faces[face_ids], return_inverse=True)
        compact = compact.reshape(-1, 3)
        local = (points[verts] - knee) / length
        edges = _edges(compact)
        rings = list(_rings(local, edges, axis))
        rings = [r for r in rings if 7 <= len(r[0]) <= 56 and r[2] < .045]
        lower = [r for r in rings if r[1] <= -.17]
        upper = [r for r in rings if r[1] > .08]
        if not lower or not upper:
            continue
        # Estimate the solver size without walking every candidate strip.
        heights = np.sort(local @ axis)
        starts = {r[1]: np.searchsorted(heights, r[1]-1.e-8) for r in lower}
        ends = {r[1]: np.searchsorted(heights, r[1]+1.e-8) for r in upper}
        candidates = []
        for a, z0, span0, cost0 in lower:
            for b, z1, span1, cost1 in upper:
                if require_equal and len(a) != len(b):
                    continue
                if ((len(a)-len(b)) % 2 or max(len(a)-1, len(b)-1) > 1.5 * min(len(a)-1, len(b)-1)
                        or set(a) & set(b)):
                    continue
                score = (abs(z0-lower_target) + abs(z1-upper_target)
                         + .040 * (len(a) != len(b))
                         + .5*(span0+span1) + .025*(cost0+cost1))
                candidates.append((score, a, b, ends[z1]-starts[z0], z1-z0))
        # One strip test walks the component. Avoid doing thousands of
        # full walks on dense meshes where every chart is too large.
        chosen = nsmallest(12, candidates, key=lambda x: x[0])
        if len(candidates) > 12:
            # Preserve a few narrower alternatives if the closest rings
            # would make the mean-value solve too large.
            chosen += nsmallest(3, (x for x in candidates if x[3] < 800), key=lambda x: x[0])
            chosen.append(min(candidates, key=lambda x: (x[4], x[0])))
            chosen = sorted({id(x): x for x in chosen}.values(), key=lambda x: x[0])
        for score, a, b, _, _ in chosen:
            if best is not None and score >= best[0]:
                break
            strip = _strip(compact, local, edges, a, b)
            if strip is not None:
                ids, seam1, seam2 = strip
                if not 25 < len(np.unique(compact[ids])) < 800:
                    continue
                best = score, (face_ids[ids], verts[a], verts[b], verts[seam1], verts[seam2])
                break
    return None if best is None else best[1]


def _arc(points):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] <= 1.e-9 or np.min(np.diff(distance)) < 1.e-5 * distance[-1]:
        raise ValueError("Degenerate ring")
    return distance / distance[-1]


def _chart(xyz, faces, lower, upper, left, right):
    """Map one opened tube to a rectangle with mean-value coordinates.

    The two seam paths follow independent UVs but share surface positions.
    This parametrization does not depend on the UV island's aspect ratio.
    """
    uv = np.zeros((len(xyz), 2))
    uv[lower, 0] = _arc(xyz[lower])
    uv[upper, 0] = _arc(xyz[upper])
    uv[upper, 1] = 1.
    uv[left, 1] = uv[right, 1] = _arc(xyz[left])
    uv[right, 0] = 1.
    fixed = np.zeros(len(xyz), dtype=bool)
    fixed[np.r_[lower, upper, left, right]] = True
    if not np.any(~fixed):
        raise ValueError("Empty knee strip")
    matrix = np.zeros((len(xyz), len(xyz)))
    for i, a in enumerate(faces.T):
        b, c = faces[:, (i+1) % 3], faces[:, (i+2) % 3]
        p, q = xyz[b] - xyz[a], xyz[c] - xyz[a]
        lp, lq = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
        vertex_area = np.linalg.norm(np.cross(p, q), axis=1)
        if np.any(vertex_area < 1.e-7 * lp * lq + 1.e-15):
            raise ValueError("Degenerate triangle")
        weights = (lp * lq - (p*q).sum(1)) / vertex_area
        np.add.at(matrix, (a, b), weights/lp)
        np.add.at(matrix, (a, c), weights/lq)
    matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1.e-12)
    uv[~fixed] = np.linalg.solve(np.eye((~fixed).sum()) - matrix[~fixed][:, ~fixed],
                                 matrix[~fixed][:, fixed] @ uv[fixed])
    return uv


def _bridge(lower, upper, param, step):
    """Join two rings with equal counts, or absorb two edges at a 3/5 pole."""
    if len(lower) == len(upper):
        return [(a, b, d, c) for a, b, c, d in
                zip(lower, lower[1:], upper, upper[1:])]
    reverse = len(upper) > len(lower)
    large, small = (upper, lower) if reverse else (lower, upper)
    n, m = len(large)-1, len(small)-1
    if (n-m) % 2 or n-m > m*.5:
        raise ValueError("Incompatible ring sizes")
    changes = set(np.rint((np.arange((n-m)//2)+.5) * m / ((n-m)//2)).astype(int))
    quads, i = [], 0
    sign = 1. if reverse else -1.
    for j in range(m):
        if j in changes:
            a, b, c = large[i:i+3]
            pole = small[j]
            # Move the middle of three collinear corners outwards to
            # form a diamond. Keep these changes away from the crease.
            param[b][1] += .39*step*sign
            param[pole][1] -= .12*step*sign
            quads.append((a, b, c, pole))
            i += 2
        quads.append((large[i], large[i+1], small[j+1], small[j]))
        i += 1
    if i != n:
        raise ValueError("Open transition")
    return [q[::-1] for q in quads] if reverse else quads


def _grid(chart, lower, upper, heights):
    """Distribute regular rings through the fold and change count distally."""
    count = len(chart)
    param = chart.tolist()
    previous = lower.tolist()
    quads = []
    seam = []
    for i, t in enumerate(heights[1:-1], 1):
        size = len(lower) if i == 1 else len(upper)
        u = np.linspace(0., 1., size)
        if i == 1:
            u = .44*chart[lower, 0] + .56*u
        else:
            factor = .1 + .52*t**4
            u = (1.-factor)*u + factor*chart[upper, 0]
        u[0], u[-1] = 0., 1.
        current = list(range(len(param), len(param)+size))
        for a in u:
            param.append([a, t])
        quads.extend(_bridge(previous, current, param, t-heights[i-1]))
        previous = current
        seam.append((current[0]-count, current[-1]-count))
    quads.extend(_bridge(previous, upper.tolist(), param, 0.))
    return np.asarray(param[count:]), np.asarray(quads), np.asarray(seam)


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _sample(chart, faces, targets):
    """Use the same barycentric map for positions, UV, normals and skin."""
    a, b, c = chart[faces].transpose(1, 0, 2)
    d = _cross(b-a, c-a)
    if np.min(d) <= 1.e-11:
        raise ValueError("Folded cylindrical chart")
    offset = targets[:, None, :] - a
    u = _cross(offset, c-a) / d
    v = _cross(b-a, offset) / d
    maximum = np.minimum(np.minimum(u, v), 1.-u-v)
    if maximum.max(axis=1).min() < -1.e-6:
        raise ValueError("Outside chart")
    f = maximum.argmax(axis=1)
    i = np.arange(len(f))
    u, v = u[i, f], v[i, f]
    weights = np.clip(np.stack((1.-u-v, u, v), axis=1), 0., 1.)
    return faces[f], weights / weights.sum(axis=1, keepdims=True)


@dataclass
class Grid:
    # Face endpoints before len(old) refer to source vertices via old.
    # Subsequent vertices are new and reference three original donors.
    old: np.ndarray
    keep: np.ndarray
    faces: np.ndarray
    donors: np.ndarray
    weights: np.ndarray
    seam: np.ndarray
    rings: int

    def interpolate(self, values):
        return np.einsum('ijk,ij->ik', values[self.donors], self.weights)


def make_grid(points, faces, paths, hip, knee, ankle):
    """Rebuild the centre only. Retain both external boundary rows exactly."""
    hip, knee, ankle = np.asarray((hip, knee, ankle), dtype=float)
    if not np.isfinite([hip, knee, ankle]).all() or np.linalg.norm(hip-ankle) < 1.e-8:
        raise ValueError("Invalid hinge")
    old, local = np.unique(faces, return_inverse=True)
    if not 25 < len(old) < 800:
        raise ValueError("Unsupported patch size")
    local = local.reshape(-1, 3)
    xyz = points[old]
    if (not np.isfinite(xyz).all() or len(paths) != 4
            or any(len(path) < 2 or not np.isin(path, old).all() for path in paths)):
        raise ValueError("Invalid tube boundary")
    lower, upper, left, right = [np.searchsorted(old, path) for path in paths]
    if not 7 <= min(len(lower), len(upper)) <= max(len(lower), len(upper)) <= 56:
        raise ValueError("Unsupported resolution")
    chart = _chart(xyz, local, lower, upper, left, right)
    axis = (hip-ankle) / np.linalg.norm(hip-ankle)
    z = (xyz-knee) @ axis
    low, high = np.median(z[lower]), np.median(z[upper])
    length = min(np.linalg.norm(hip-knee), np.linalg.norm(ankle-knee))
    if low > -.17*length or high < .076*length:
        raise ValueError("Insufficient support around the pivot")
    # One row on the hinge. The two rows changing column count are on
    # the lower shin. Evenly sized cells become denser near the patella.
    hinge = -low / (high-low)
    # Stabilize half-ring choices against coordinate transforms and unit changes.
    below = int(np.clip(round(round(float(-low / (.033*length)), 9)), 6, 12))
    above = int(np.clip(round(round(float(high / (.027*length)), 9)), 4, 8))
    heights = np.r_[hinge*(1.-np.linspace(1., 0., below+1)**1.34),
                    hinge+(1.-hinge)*np.linspace(0., 1., above+1)[1:]**1.18]
    param, quads, seam = _grid(chart, lower, upper, heights)
    a, b, c = chart[local].transpose(1, 0, 2)
    if np.all(_cross(b-a, c-a) < 0.):
        local = local[:, ::-1]
        quads = quads[:, ::-1]
    donors, weights = _sample(chart, local, param)
    return Grid(old, old[np.r_[lower, upper]], quads, old[donors], weights, seam,
                len(heights)-2)
