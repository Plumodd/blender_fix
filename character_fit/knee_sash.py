"""Fan a loose rear sash around the rising calf, keeping its waist fixed."""
from dataclasses import dataclass
from math import radians

import numpy as np

from .costume_skin import _islands, _smooth


@dataclass
class _Ribbon:
    lever: np.ndarray
    probes: np.ndarray
    arms: np.ndarray
    radius: float

    def shift(self, angle):
        # A ribbon is bound to the torso. Its collider extends past the knee
        # patch, so use the swept, tapered calf rather than just that patch.
        a = radians(angle + 1.5)
        c, s = np.cos(a), np.sin(a)
        x, y, z = self.probes.T

        def clear(turn):
            d = self.arms * (np.exp(1j*turn) - 1.)
            lateral = np.maximum(0., x + d.real)
            height = z + d.imag
            reach = np.hypot(y, height)
            # Keep the outside route even after the shin passes a vertex.
            # The radius includes room for calf trim and inter-key motion.
            gap = np.maximum(0., c*y + s*height)
            width = self.radius * np.clip(1.48 - .8*(reach - .45), 1., 1.48)
            return np.all(np.hypot(lateral, gap) + np.maximum(reach-1.05, 0.) >= width)

        if angle <= 0. or clear(0.):
            return np.zeros_like(self.lever)
        # One bounded turn for the entire strip prevents local kinks and
        # keeps the tip from swinging into neighbouring costume layers.
        lo, hi = 0., .48
        for _ in range(10):
            mid = .5*(lo+hi)
            if clear(mid):
                hi = mid
            else:
                lo = mid
        return self.lever * (np.exp(1j*hi) - 1.)


@dataclass
class _Sashes:
    ids: np.ndarray
    ribbons: list
    frame: np.ndarray

    def offsets(self, angle, skin_delta):
        """Return world pre-skin offsets. Pelvis weights remain unchanged."""
        d = np.concatenate([r.shift(angle) for r in self.ribbons])
        return d.real[:, None] * self.frame[0] + d.imag[:, None] * self.frame[2]


def _ribbon(q, edges, radius):
    x, y, z = q.T
    # Use the free end's side, not the knot: the latter can be quite close
    # to the centre line. Never pull a broad shared panel with both legs.
    low = z < .2
    if (not low.any() or np.median(x[low]) <= 0. or y.min() < .5*radius
            or np.ptp(z) < .75 or not .65 < z.max() < 1.55):
        return None
    near = (np.abs(x) < 1.6*radius) & (np.hypot(y, z) < 1.) & (z < .8)
    if not near.any():
        return None
    # Turn in the lateral/vertical plane below the attachment, then ease
    # into a rigid translation so the free end retains its original drape.
    top = z.max() - .135
    bend = top - .4
    root = x[np.abs(z-top) < .05]
    mid = x[np.abs(z-bend) < .105]
    if not len(root) or not len(mid):
        return None
    pivot = complex(np.median(root), top)
    tail = complex(np.median(mid), bend)
    p = x + 1j*z
    lever = (p - pivot + (tail - p)*_smooth(.5 + (bend-z)/.56)) * _smooth((top-z)/.14)
    # Sparse strips may put an edge through the shin while both corners
    # clear it. Midpoints interpolate the actual endpoint displacements.
    probes = np.vstack((q, q[edges].mean(1)))
    arms = np.r_[lever, lever[edges].mean(1)]
    return _Ribbon(lever, probes, arms, radius)


def prepare(body, xyz, rows, kinds, side, pivot, frame, length, radius, ids):
    """Select only detached, torso-bound sash islands behind this leg."""
    mask = np.asarray(kinds) == "sash"
    idx = np.flatnonzero(mask)
    if not len(ids) or not len(idx) or length <= 0. or radius <= 0.:
        return None
    xyz = np.asarray(xyz, dtype=float)
    frame = np.asarray(frame, dtype=float).copy()
    if side == ".R":
        frame[0] *= -1.
    edges = np.empty(2*len(body.data.edges), dtype=np.int32)
    body.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    # Join UV splits for classification. Reject every island with a real
    # edge into a different material instead of tearing that seam.
    _, first, inv = np.unique(np.rint(xyz[idx]/(length*2.e-6)), axis=0,
                              return_index=True, return_inverse=True)
    seams = np.column_stack((idx, idx[first[inv.ravel()]]))
    roots = _islands(mask, np.vstack((edges, seams)))
    external = edges[mask[edges].sum(1) == 1]
    forbidden = np.unique(roots[np.r_[external.ravel(), ids]])
    inside = edges[mask[edges].all(1)]
    selected, ribbons = [], []
    for key in np.setdiff1d(np.unique(roots[idx]), forbidden):
        group = idx[roots[idx] == key]
        if len(group) < 8 or not all(rows[i] and all(k.startswith("DEF-spine") for k in rows[i])
                                    for i in group):
            continue
        pairs = inside[roots[inside[:, 0]] == key]
        q = (xyz[group] - pivot) @ frame.T / length
        ribbon = _ribbon(q, np.searchsorted(group, pairs), radius/length)
        if ribbon is not None:
            selected.append(group)
            ribbons.append(ribbon)
    if not ribbons:
        return None
    return _Sashes(np.concatenate(selected), ribbons, frame*length)
