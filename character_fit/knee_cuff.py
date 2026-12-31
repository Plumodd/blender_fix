"""Compress a short trouser cuff as a folded sheet in deep flexion."""
from dataclasses import dataclass
from math import radians

import numpy as np

from .costume_skin import _islands, _smooth


def _rotation(weights, angle):
    # Rotation of rigid thigh/shin DQ blends in the common bisector frame.
    turn = np.exp(.5j * radians(angle))
    q = 1. - weights + weights * turn
    return q / q.conjugate() / turn


def compression(angle, points, length):
    """Share the closing distance between the two sides of a folded leg."""
    if angle < 136.:
        return np.zeros(len(points))
    y, z = points[:, 1:].T
    t = np.abs(z) / length
    shrink = np.cos(radians(68.)) - np.cos(radians(angle * .5))
    # A thick rolled hem meets the belly of the calf first. The rim is
    # allowed to translate with the thigh before the calf starts to taper.
    return (np.where(z < 0., .94 + .40*_smooth((t-.34)/.14), .37*_smooth((t-.36)/.09)) * z * shrink
            * _smooth((t-.15)/.16) * _smooth((.73-t)/.19)
            * _smooth((y-.13)/.85))


@dataclass
class _Cuff:
    ids: np.ndarray
    local: np.ndarray
    weight: np.ndarray
    fade: np.ndarray
    frame: np.ndarray
    radius: float
    length: float
    calf: np.ndarray
    calf_pos: np.ndarray
    calf_weight: np.ndarray

    def offsets(self, angle, skin_delta):
        """Return world-space pre-skin translations; leave the body untouched."""
        out = np.zeros_like(self.local)
        if angle <= 106.:
            return out
        # Measure the corrected shin at the height of the cuff. Leave room
        # for a thin band and the chords between sparse samples of the calf.
        calf = self.calf_pos + (np.asarray(skin_delta)[self.calf] @ self.frame.T) / self.radius
        back = (calf[:, 1] + 1j*calf[:, 2]) * _rotation(self.calf_weight, angle)
        gap = np.clip(back.imag.max() + .087, .058, .116)
        # Beyond a deep squat the cloth cannot keep following the calf
        # without folding the facing through the thigh. Bound the rotation
        # and pressure together, preserving the spacing of adjacent folds.
        rot = _rotation(self.weight, min(angle, 139.))
        h = ((self.local[:, 1] + 1j*self.local[:, 2]) * rot).imag
        low = h[self.fade > .95].min()
        if low >= gap:
            return out
        # One affine compression for outer cloth, facing and rolled hem.
        # Projecting individual points would collapse adjacent layers.
        amount = min(.82, (gap-low) / (.30-low)) * _smooth((angle - 106.) / 12.)
        shift = 1j * (amount * (.30-h) * self.fade) / rot
        limit = .72 - .022*_smooth((angle - 139.) / 15.)
        shift *= limit / max(limit, np.abs(shift).max())
        shift += (1j * compression(angle, self.local, self.length) * self.fade
                  / _rotation(self.weight, angle))
        out[:, 1], out[:, 2] = shift.real, shift.imag
        return (out * self.radius) @ self.frame


def prepare(body, xyz, rows, kinds, side, pivot, frame, length, radius, ids):
    """Find a complete short cuff on this thigh, rejecting ambiguous regions."""
    if not len(ids) or length <= 0. or radius <= 0.:
        return None
    frame = np.asarray(frame, dtype=float)
    local = (np.asarray(xyz, dtype=float) - pivot) @ frame.T / radius
    x, y, z = local.T
    l = length / radius
    calf = np.flatnonzero((z[ids] < -.28*l) & (z[ids] > -.43*l)
                          & (np.abs(x[ids]) < .85) & (y[ids] > .72))
    if len(calf) < 4:
        return None
    thigh, shin = "DEF-thigh" + side, "DEF-shin" + side
    allowed = {thigh, thigh + ".001", shin, shin + ".001"}
    # The stock costume classifier groups trousers and stockings under
    # "leg". Exclude the verified leg itself before looking for a sleeve.
    mask = ((np.asarray(kinds) == "leg") & (z > .10*l) & (z < .70*l)
            & (np.hypot(x, y) < 2.65))
    mask[ids] = False
    idx = np.flatnonzero(mask)
    if len(idx) < 18:
        return None
    edges = np.empty(2*len(body.data.edges), dtype=np.int32)
    body.data.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    _, first, inverse = np.unique(np.rint(local[idx]*1.e5), axis=0,
                                 return_index=True, return_inverse=True)
    seams = np.column_stack((idx, idx[first[inverse.ravel()]]))
    roots = _islands(mask, np.vstack((edges, seams)))
    # Ignore leg segments continuing down past the candidate window, and
    # the upper end of the very same mesh as the leg.
    blocked = z <= .10*l
    blocked[ids] = True
    borders = edges[(mask[edges].any(axis=1)) & (blocked[edges].any(axis=1))]
    candidates = []
    for key in np.setdiff1d(np.unique(roots[idx]), np.unique(roots[borders])):
        part = idx[roots[idx] == key]
        if len(part) < 18 or not .14*l < z[part].min() < .42*l or z[part].max() < .44*l:
            continue
        rim = part[z[part] < z[part].min() + 1.2]
        theta = np.sort(np.arctan2(y[rim], x[rim]))
        if len(rim) < 12 or np.diff(np.r_[theta, theta[0]+2.*np.pi]).max() > 1.25:
            continue
        candidates.append(part)
    if len(candidates) != 1:
        return None
    part = candidates[0]
    fade = (_smooth((y[part]-.85)/.70) * _smooth((2.5-np.abs(x[part]))/.60)
            * _smooth((.63*l-z[part])/(.16*l)))
    selected = part[fade > 0.]
    fade = fade[fade > 0.]
    if np.count_nonzero(fade > .95) < 4:
        return None
    if not all(rows[i] and allowed.issuperset(rows[i]) for i in selected):
        return None

    def weight(indices):
        return np.array([rows[i].get(shin, 0.) + rows[i].get(shin + ".001", 0.)
                         for i in indices])

    return _Cuff(selected, local[selected], weight(selected), fade, frame, radius, l,
                 calf, local[ids[calf]], weight(ids[calf]))
