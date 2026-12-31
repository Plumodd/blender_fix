"""Articulated template placement and bounded, smooth surface registration."""
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .landmarks import detect


def load_template():
    with np.load(Path(__file__).with_name("hm08.npz"), allow_pickle=False) as data:
        return dict(data)


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-9:
        raise ValueError("定位点重合，请分开相邻的关节。")
    return v / length


def _frame(axis, transverse):
    x = _unit(axis)
    if abs(x @ _unit(transverse)) > .998:
        transverse = np.array([1., 0., 0.])
    z = _unit(np.cross(x, transverse))
    return np.stack([x, np.cross(z, x), z])


def _hand_surface(v, j, side, h):
    """Find the broad palm axis, also for arms with a forward-pointing wrist."""
    off = v - j["wrist" + side]
    direction = _unit(j["hand" + side] - j["wrist" + side])
    t = off @ direction
    r = np.linalg.norm(off, axis=1)
    mask = (r < h * .17) & (t > r * .51)
    off, t = off[mask], t[mask]
    if len(t) < 18:
        return _frame(direction, [0., -1., 0.]), np.full(3, h * .10)
    length = np.percentile(t, 99)
    fingers = off[t > .74 * length]
    axis = _unit(.72 * _unit(fingers.mean(axis=0)) + .28 * direction)
    cloud = off - np.outer(off @ axis, axis)
    across = np.linalg.eigh(np.cov(cloud.T))[1][:, -1]
    if across[1] > 0:
        across = -across
    frame = _frame(axis, across)
    local = off @ frame.T
    width = np.ptp(np.percentile(local[:, 1], [2, 98]))
    return frame, np.array((length, width, (length + width) * .5))


def _head_box(v, j, h):
    upper = v[(v[:, 2] > j["head"][2] - .024 * h)
              & (np.abs(v[:, 0] - j["top"][0]) < .145 * h)]
    if len(upper) < 8:
        raise ValueError("头部定位过高，请将头部起点移到双耳之间。")
    a, b = np.percentile(upper, [.3, 99.7], axis=0)
    return np.array([j["top"][0], (a[1] + b[1]) * .5, j["top"][2]]), (
        np.array([b[0] - a[0], b[1] - a[1], j["top"][2] - j["head"][2]]))


def _affine(a, b, matrix):
    return matrix, b - a @ matrix


def _placement(src, dst, p, q):
    h0, h = np.ptp(src[:, 2]), np.ptp(dst[:, 2])
    s = h / h0
    maps = {}

    def span(key, start, end, radius, ref=(0., -1., 0.)):
        a, b = p[end] - p[start], q[end] - q[start]
        scale = np.linalg.norm(b) / np.linalg.norm(a)
        mat = _frame(a, ref).T @ np.diag([scale, radius, radius]) @ _frame(b, ref)
        maps[key] = _affine(p[start], q[start], mat)

    width = np.linalg.norm(q["shoulder.L"] - q["shoulder.R"])
    width /= np.linalg.norm(p["shoulder.L"] - p["shoulder.R"])
    span("torso", "pelvis", "neck", np.clip(width, .76 * s, 1.26 * s))
    span("neck", "neck", "head", s)
    a, size_a = _head_box(src, p, h0)
    b, size_b = _head_box(dst, q, h)
    maps["head"] = _affine(a, b, np.diag(np.clip(size_b / size_a, .62 * s, 2.1 * s)))
    for side in (".L", ".R"):
        for part, start, end in (
            ("upperarm", "shoulder", "elbow"), ("lowerarm", "elbow", "wrist"),
            ("upperleg", "hip", "knee"), ("lowerleg", "knee", "ankle"),
        ):
            span(part + side, start + side, end + side, s)
        span("foot" + side, "ankle" + side, "toe" + side, s, (1., 0., 0.))
        frame_a, size_a = _hand_surface(src, p, side, h0)
        frame_b, size_b = _hand_surface(dst, q, side, h)
        scale = np.clip(size_b / np.maximum(size_a, 1e-7), .60 * s, 1.65 * s)
        maps["hand" + side] = _affine(p["wrist" + side], q["wrist" + side],
                                        frame_a.T @ np.diag(scale) @ frame_b)
    return maps


def _segment(name):
    for part in ("upperarm", "lowerarm", "upperleg", "lowerleg"):
        if name.startswith(part):
            return part + name[-2:]
    if name.startswith(("finger", "metacarpal", "wrist")):
        return "hand" + name[-2:]
    if name.startswith(("foot", "toe")):
        return "foot" + name[-2:]
    if name.startswith(("root", "spine", "breast", "pelvis", "clavicle", "shoulder")):
        return "torso"
    if name.startswith("neck"):
        return "neck"
    return "head"


def _neighbors(faces, n):
    # Closed quad topology, one directed half-edge for each neighbour.
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    degree = np.bincount(a, minlength=n).clip(1)

    def smooth(values, steps, factor=.60):
        for _ in range(steps):
            sums = np.stack([np.bincount(a, weights=col, minlength=n)
                             for col in values[b].T], axis=1)
            values = (1. - factor) * values + factor * sums / degree[:, None]
        return values
    return a, b, smooth


def _field(points, displacement, cell):
    """Interpolate a continuous spatial field across nearby folds and cavities.

    Splat onto only occupied grid nodes. Averaging on the surface alone lets
    the two walls of an eyelid, a toe or the lips move through one another.
    """
    grid = points / cell
    lower = np.floor(grid).astype(np.int64)
    offsets = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    corners = lower[:, None, :] + offsets
    factors = np.prod(1. - np.abs(grid[:, None, :] - corners), axis=2)
    keys = (corners @ np.array([100000000, 10000, 1])).ravel()
    ids = np.unique(keys, return_inverse=True)[1].ravel()
    den = np.bincount(ids, weights=factors.ravel()).clip(1e-9)
    result = []
    for col in displacement.T:
        smooth = np.bincount(ids, weights=(col[:, None] * factors).ravel()) / den
        result.append(np.sum(factors * smooth[ids].reshape(factors.shape), axis=1))
    return np.stack(result, axis=1)


def intersections(coords, faces):
    """Return overlapping polygon pairs, excluding topological neighbours."""
    tree = BVHTree.FromPolygons(coords.tolist(), faces.tolist())
    return [(i, j) for i, j in tree.overlap(tree) if i < j
            and not (set(faces[i]) & set(faces[j]))]


def _ease_placement(src, points, faces, ref, joints, height):
    """Correct the initial warp before projection for close feet and short necks."""
    pairs = intersections(points, faces)
    if not pairs:
        return points
    h0 = np.ptp(src[:, 2])
    floor = ref["ankle.L"][2]
    knee = ref["knee.L"][2]
    origin = joints["pelvis"][0]
    # Foot widths can exceed the space between the two shoe centres. Use a
    # monotone transverse displacement with its maximum at the inner surface.
    for sign in (-1., 1.):
        use = (src[:, 0] * sign > 0) & (src[:, 2] < knee)
        x = (points[use, 0] - origin) * sign
        margin = .002 * height
        correction = max(0., margin - x.min())
        if correction:
            width = max(.038 * height, 1.4 * correction)
            factor = np.clip((knee - src[use, 2]) / max(knee - 2. * floor, .001), 0., 1.)
            points[use, 0] += sign * correction * factor * np.exp(-((x - x.min()) / width)**2)
    # Smooth only the displacement around crossing folds, keeping the original
    # mouth cavity, eyelids and finger sizes as rest-shape detail.
    neutral = src * (height / h0)
    for cell in (.021, .029, .039, .052):
        pairs = intersections(points, faces)
        if not pairs:
            break
        ids = np.unique(faces[np.asarray(pairs).ravel()])
        radius = cell * h0
        bins = np.rint((src[ids] - src[ids[0]]) / (.40 * radius))
        centers = src[ids[np.unique(bins, return_index=True, axis=0)[1]]]
        distance = np.full(len(src), np.inf)
        for center in centers[:160]:
            delta = src - center
            distance = np.minimum(distance, np.einsum("ij,ij->i", delta, delta))
        factor = np.exp(-distance / (2. * radius)**2)
        field = neutral + _field(src, points - neutral, radius)
        points += (field - points) * factor[:, None]
    return points


def _guard_folds(start, coords, faces, h):
    """Back off the surface projection around newly crossed folds."""
    best, count = coords.copy(), np.inf
    for k in range(8):
        collisions = intersections(coords, faces)
        if not collisions:
            return coords
        if len(collisions) < count:
            best, count = coords.copy(), len(collisions)
        ids = np.unique(faces[np.asarray(collisions).ravel()])
        # Compact spatial bins bound the cost on badly intersecting inputs.
        radius = (.012 + .005 * k) * h
        bins = np.rint((start[ids] - start[ids[0]]) / (.55 * radius))
        centers = start[ids[np.unique(bins, return_index=True, axis=0)[1]]]
        if len(centers) > 150:
            break
        dist = np.full(len(coords), np.inf)
        for center in centers:
            delta = start - center
            dist = np.minimum(dist, np.einsum("ij,ij->i", delta, delta))
        blend = (.45 + .05 * k) * np.exp(-dist / (radius * radius))
        coords = coords + blend[:, None] * (start - coords)
    return best


def _relax(coords, faces, tree, h, iterations, detail):
    """Fit broad shape before finer detail. Do not collapse fingers or inner lips."""
    a, b, smooth = _neighbors(faces, len(coords))
    start = coords.copy()
    # Limit local shear where neighbouring transforms diverge, not just distance.
    lengths = np.linalg.norm(start[a] - start[b], axis=1)
    shortest = np.full(len(start), h)
    np.minimum.at(shortest, a, lengths)
    limit = np.clip(shortest * 1.5, .003 * h, .012 * h)
    for k in range(iterations):
        progress = k / max(iterations - 1, 1)
        targets = np.array([tree.find_nearest(v)[0] for v in coords])
        delta = targets - coords
        distance = np.linalg.norm(delta, axis=1)
        # A large capture radius initially, a smaller cap close to the target.
        cap = (.021 - .015 * progress) * h
        delta *= np.minimum(1., cap / (distance + 1e-10))[:, None]
        delta = smooth(delta, 1 + int(8 * (1. - progress)**2))
        delta = _field(coords, delta, h * (.006 + .022 * (1 - progress)**2))
        delta = delta * (1. - .55 * detail[:, None])
        delta = smooth(coords + .65 * delta - start, 2, .26) + start - coords
        strain = np.linalg.norm(delta[a] - delta[b], axis=1) / (lengths + 1e-10)
        peak = np.zeros(len(coords))
        np.maximum.at(peak, a, strain)
        gain = np.minimum(1., np.minimum(.36 / (peak + 1e-8),
                                          limit / (np.linalg.norm(delta, axis=1) + 1e-10)))
        coords += delta * smooth(gain[:, None], 2, .35)
    coords = _guard_folds(start, coords, faces, h)
    distances = np.array([tree.find_nearest(v)[3] for v in coords])
    return coords, np.percentile(distances, [50, 95, 99]) / h


def _carry_landmarks(bones, start, coords, segments):
    """Translate rig details by a neighbourhood average of the surface motion."""
    result = {}
    for name, ends in bones.items():
        part = _segment(name)
        if part.startswith("hand") or part == "head":
            index = segments[part]
            pool = start[index]
            moved = []
            for x in ends:
                dist = np.sum((pool - x)**2, axis=1)
                near = np.argpartition(dist, 31)[:32]
                weights = 1. / (dist[near] + max(1e-12, np.mean(dist[near]) * .5))
                ids = index[near]
                moved.append(x + np.average(coords[ids] - start[ids], axis=0, weights=weights))
            ends = moved
        result[name] = tuple(Vector(x) for x in ends)
    return result


def fit(template, points, mesh_faces, joints, iterations=8):
    src = template["coords"].astype(float)
    p = detect(src)
    q = {key: np.array(value, dtype=float) for key, value in joints.items()}
    maps = _placement(src, points, p, q)
    names = template["names"]
    wi, wb, wv = (template[key] for key in ("wi", "wb", "wv"))
    part = np.array([_segment(n) for n in names])
    total = np.bincount(wi, weights=wv)
    coords = np.zeros_like(src)
    detail = np.zeros(len(coords))
    segments = {}
    _, _, smooth = _neighbors(template["faces"], len(src))
    for name, (mat, offset) in maps.items():
        mask = (part == name)[wb]
        blend = np.bincount(wi[mask], weights=wv[mask], minlength=len(src)) / total
        segments[name] = np.flatnonzero(blend > .55)
        coords += (src @ mat + offset) * smooth(blend[:, None], 9)
        if name == "head" or name.startswith("hand"):
            detail += blend
    # The inside surfaces of two thighs may be very close together. Preserve
    # the midsagittal ordering even when a target stance is much narrower.
    mid = q["pelvis"][0]
    h = np.ptp(points[:, 2])
    inner = ((src[:, 2] < p["pelvis"][2]) & (src[:, 2] > p["knee.L"][2])
             & (np.abs(src[:, 0]) < .08))
    dx = coords[inner, 0] - mid
    coords[inner, 0] = mid + np.sign(src[inner, 0]) * np.maximum(
        dx * np.sign(src[inner, 0]), np.abs(src[inner, 0]) * h / np.ptp(src[:, 2]) * .48)
    bones = {}
    for name, ends in zip(names, template["bones"]):
        mat, offset = maps[_segment(name)]
        bones[str(name)] = ends @ mat + offset
    if not np.isfinite(coords).all():
        raise ValueError("网格包含无效坐标，无法完成拟合。")
    tree = BVHTree.FromPolygons(points.tolist(), mesh_faces, all_triangles=False)
    initial = coords.copy()
    coords = _ease_placement(src, coords, template["faces"], p, q, h)
    coords, errors = _relax(coords, template["faces"], tree, np.ptp(points[:, 2]),
                            iterations, detail)
    bones = _carry_landmarks(bones, initial, coords, segments)
    return coords, bones, errors
