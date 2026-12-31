"""Lift a short rear hem over the rising calf in deep knee flexion."""
from dataclasses import dataclass
from math import radians

import numpy as np

from .costume_skin import _islands, _smooth


def _turn(weight, angle):
    q = 1. - weight + weight * np.exp(.5j * radians(angle))
    return q / q.conjugate()


@dataclass
class _Hem:
    ids: np.ndarray
    local: np.ndarray
    weight: np.ndarray
    fade: np.ndarray
    frame: np.ndarray
    radius: float
    calf: np.ndarray
    calf_pos: np.ndarray
    calf_weight: np.ndarray
    distal: float = 0.
    high: float = 0.

    def offsets(self, angle, skin_delta):
        """World deltas before skinning, accounting for any shin influence."""
        out = np.zeros_like(self.local)
        if angle <= 104.:
            return out
        turn = np.exp(1j * radians(angle))
        calf = self.calf_pos + (np.asarray(skin_delta)[self.calf] @ self.frame.T) / self.radius
        wall = ((calf[:, 1] + 1j*calf[:, 2]) * _turn(self.calf_weight, angle) / turn).real
        # The distal shin remains rigid even when the knee solver compresses
        # the upper calf. Keep its original rear envelope as a lower bound.
        height = np.clip(max(wall.max(), self.calf_pos[:, 1].max()), 1., 1.65)
        # A short skirt contacts the shin farther from the knee. Blend
        # over to that cross-section so proximal trim cannot lift a hem
        # it never reaches. Allow room for the chords of a sparse flounce.
        if self.high:
            height += self.high * (self.distal + .06 - height)
        rot = _turn(self.weight, angle)
        p = (self.local[:, 1] + 1j*self.local[:, 2]) * rot
        depth = height + .18 - (p / turn).real
        # Slide the hem up the back of the thigh with a soft contact ramp.
        # Preserve a little spacing between the folds on the compressed side.
        d = np.maximum(0., depth) + np.maximum(0., .50 - np.abs(depth))**2 / 2.
        direction = complex(-.50, .86)
        amount = .82 * d / (direction / turn).real
        shift = direction * amount * self.fade * _smooth((angle-104.)/10.) / rot
        out[:, 1], out[:, 2] = shift.real, shift.imag
        return (out * self.radius) @ self.frame


def prepare(body, xyz, rows, kinds, side, pivot, frame, length, radius, ids):
    """Bind the rear of a shared short skirt, leaving accessories and trains alone."""
    mask = np.asarray(kinds) == "skirt"
    idx = np.flatnonzero(mask)
    if not len(ids) or len(idx) < 24 or length <= 0. or radius <= 0.:
        return None
    xyz = np.asarray(xyz, dtype=float)
    frame = np.asarray(frame, dtype=float)
    local = (xyz - pivot) @ frame.T / radius
    x, y, z = local.T
    l = length / radius
    calf = np.flatnonzero((z[ids] < -.32*l) & (z[ids] > -.5*l)
                          & (np.abs(x[ids]) < .85) & (y[ids] > .55))
    if len(calf) < 3:
        return None
    # Join coincident UV seams for classification only.
    edges = np.empty(2*len(body.data.edges), dtype=np.int32)
    body.data.edges.foreach_get('vertices', edges)
    _, first, inverse = np.unique(np.rint(xyz[idx]/(length*2.e-6)), axis=0,
                                  return_index=True, return_inverse=True)
    seams = np.column_stack((idx, idx[first[inverse.ravel()]]))
    roots = _islands(mask, np.vstack((edges.reshape(-1, 2), seams)))
    panels, short = [], []
    for key in np.unique(roots[idx]):
        part = idx[roots[idx] == key]
        if (len(part) >= 24 and .1*l < z[part].min() < .64*l and z[part].max() > .61*l
                and np.ptp(x[part]) > .52*l and y[part].min() < -.15*l and y[part].max() > .18*l):
            (panels if z[part].min() < .50*l else short).append(part)
    # Preserve the established selection when a second, shorter panel
    # shares the same material category.
    if not panels:
        panels = short
    if len(panels) != 1:
        return None
    part = panels[0]
    # Use a common centre for both driver sets. Their weights add to one
    # across the overlap and taper to zero on the opposite side.
    mid = .5 * (xyz[part, 0].max() + xyz[part, 0].min())
    across = (xyz[part, 0] - mid) / radius * (1. if side == ".L" else -1.)
    fade = (_smooth(.5 + across/1.24) * _smooth((3.25-np.abs(x[part]))/.75)
            * _smooth((y[part]-.85)/.95) * _smooth((l-z[part])/(.27*l)))
    selected = part[fade > 0.]
    fade = fade[fade > 0.]
    high = float(_smooth((z[part].min()/l - .50)/.06))
    if np.count_nonzero((fade > .95) & (z[selected] < (.66 if high else .52)*l)) < 3:
        return None
    shin = "DEF-shin" + side

    def weight(indices):
        return np.array([rows[i].get(shin, 0.) + rows[i].get(shin + ".001", 0.)
                         for i in indices])

    distal = 0.
    if high:
        # Restrict the probe to this shin, even if the other leg has a
        # larger ornament close to the centre. No trim weights are edited.
        probe = np.flatnonzero((z > -.85*l) & (z < -.57*l) & (np.abs(x) < 1.10)
                               & (y > 0.) & np.isin(kinds, ("body", "leg")))
        probe = probe[weight(probe) > .90]
        if not len(probe):
            return None
        distal = float(np.clip(y[probe].max(), 1., 1.65))

    return _Hem(selected, local[selected], weight(selected), fade, frame, radius,
                calf, local[ids[calf]], weight(ids[calf]), distal, high)
