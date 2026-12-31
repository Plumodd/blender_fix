"""Carry a separate calf band with the corrected skin of the same shin.

The anchor is chosen in the bind pose. Re-projecting every pose can make
the band jump across the fold and attach to the thigh.
"""
from dataclasses import dataclass
from math import radians

import numpy as np
from mathutils.bvhtree import BVHTree

from .costume_skin import _islands


def _normal(tri):
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-15)


def _blend(tri, weights):
    return (tri * weights[:, :, None]).sum(1)


def _barycentric(tri, points):
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    n /= np.maximum((n*n).sum(1, keepdims=True), 1.e-24)
    u = (n * np.cross(b-points, c-points)).sum(1)
    v = (n * np.cross(c-points, a-points)).sum(1)
    mass = np.clip(np.column_stack((u, v, 1.-u-v)), 0., 1.)
    return mass / mass.sum(1, keepdims=True)


@dataclass
class _Band:
    ids: np.ndarray
    frame: np.ndarray
    anchors: np.ndarray
    mass: np.ndarray
    rest: np.ndarray
    gap: np.ndarray
    weights: np.ndarray
    radius: float

    def offsets(self, angle, skin_delta):
        """Return world-space pre-skin deltas, one per band vertex."""
        if angle <= 0.:
            return np.zeros_like(self.gap)
        # Work entirely in the rigid shin frame. The hinge is a common
        # pivot for thigh and shin. Account for any thigh influence at
        # the upper edge of a source triangle by normalized DQ blending.
        a = radians(angle) * .5
        q = 1. - self.weights + self.weights * np.exp(1j * a)
        rot = q / q.conjugate() * np.exp(-2j * a)
        posed = self.rest + np.asarray(skin_delta)[self.anchors] @ self.frame.T
        yz = (posed[:, :, 1] + 1j * posed[:, :, 2]) * rot
        posed[:, :, 1], posed[:, :, 2] = yz.real, yz.imag
        # Transport the original normal offset instead of shrink-wrapping
        # the band. This retains the thickness of edges and buckles.
        before, after = _normal(self.rest), _normal(posed)
        axis = np.cross(before, after)
        cross = np.cross(axis, self.gap)
        scale = np.maximum(1. + np.sum(before*after, axis=1, keepdims=True), .02)
        shift = _blend(posed - self.rest, self.mass) + cross + np.cross(axis, cross)/scale
        return shift @ self.frame


def _rings(body, local, candidates, length, radius):
    """Pick whole disconnected, circumferential islands and attached details."""
    edges = np.empty(len(body.data.edges)*2, dtype=np.int32)
    body.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    idx = np.flatnonzero(candidates)
    _, first, inverse = np.unique(np.rint(local[idx]/(length*2.e-6)), axis=0,
                                  return_index=True, return_inverse=True)
    seams = np.column_stack((idx, idx[first[inverse.ravel()]]))
    roots = _islands(candidates, np.vstack((edges, seams)))
    forbidden = np.unique(roots[edges[candidates[edges].sum(1) == 1].ravel()])
    groups = np.setdiff1d(np.unique(roots[idx]), forbidden)
    rings, details = [], []
    for group in groups:
        ids = idx[roots[idx] == group]
        q = local[ids]
        if np.ptp(q[:, 2]) > 1.5 * radius or np.min(np.hypot(*q[:, :2].T)) < .36 * radius:
            continue
        theta = np.sort(np.arctan2(q[:, 1], q[:, 0]))
        if (len(ids) >= 12 and np.diff(np.r_[theta, theta[0]+2.*np.pi]).max() < 1.1
                and q[:, 2].min() > -.48 * length):
            rings.append(ids)
        else:
            details.append(ids)
    return rings, details


def prepare(body, xyz, rows, kinds, side, pivot, frame, length, radius, ids):
    """Bind a close-fitting ring to a verified shin patch, or return None."""
    if not len(ids) or radius <= 0. or length <= 0.:
        return None
    frame = np.asarray(frame, dtype=float)
    local = (np.asarray(xyz, dtype=float) - pivot) @ frame.T
    x, y, z = local.T
    candidates = ((z < -.11 * length) & (z > -.60 * length)
                  & (np.hypot(x, y) < 2.5 * radius)
                  & np.isin(kinds, ("leg", "body", "accessory")))
    candidates[ids] = False
    if not candidates.any():
        return None
    rings, details = _rings(body, local, candidates, length, radius)
    if not rings:
        return None
    remap = np.full(len(xyz), -1, dtype=np.intp)
    remap[ids] = np.arange(len(ids))
    tri = np.empty(len(body.data.loop_triangles)*3, dtype=np.int32)
    body.data.loop_triangles.foreach_get("vertices", tri)
    tri = remap[tri.reshape(-1, 3)]
    tri = tri[tri.min(axis=1) >= 0]
    source = local[ids]
    tri = tri[source[tri, 2].max(1) < -.045 * length]
    if not len(tri):
        return None
    tree = BVHTree.FromPolygons(source.tolist(), tri.tolist(), all_triangles=True)
    shin = "DEF-shin" + side
    tip = shin + ".001"
    allowed = {shin, tip, "DEF-thigh" + side, "DEF-thigh" + side + ".001"}
    accepted = []
    def check(group):
        if not all(rows[i] and allowed.issuperset(rows[i]) for i in group):
            return False
        hits = [tree.find_nearest(v) for v in local[group].tolist()]
        if any(h[0] is None for h in hits):
            return False
        if np.median([h[3] for h in hits]) > radius*.22 or max(h[3] for h in hits) > radius*.45:
            return False
        accepted.append((group, hits))
        return True
    for ring in rings:
        check(ring)
    if not accepted:
        return None
    # A clasp may comprise multiple disconnected islands. Attach only
    # parts touching the band or a previously verified clasp.
    while details:
        original = len(accepted)
        prev = local[np.concatenate([g for g, _ in accepted])]
        pending = []
        for part in details:
            if len(part)*len(prev) > 1000000:
                continue
            if np.min(np.linalg.norm(local[part, None] - prev, axis=2)) < .14*radius:
                check(part)
            else:
                pending.append(part)
        if len(accepted) == original:
            break
        details = pending
    selected = np.concatenate([g for g, _ in accepted])
    hits = [h for _, batch in accepted for h in batch]
    anchors = tri[[h[2] for h in hits]]
    rest = source[anchors]
    mass = _barycentric(rest, np.array([tuple(h[0]) for h in hits]))
    gap = local[selected] - _blend(rest, mass)
    weights = np.array([rows[i].get(shin, 0.) + rows[i].get(tip, 0.) for i in ids])
    # Eliminate the residual upper-leg pull but retain the distribution
    # across both shin segments so that the band still follows shin twist.
    for i in selected:
        total = rows[i].get(shin, 0.) + rows[i].get(tip, 0.)
        amount = rows[i].get(tip, 0.) / max(total, 1.e-12)
        rows[i] = {k: w for k, w in ((shin, 1.-amount), (tip, amount)) if w > 0.}
    return _Band(selected, frame, anchors, mass, rest, gap, weights[anchors], radius)
