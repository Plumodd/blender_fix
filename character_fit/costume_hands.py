"""Recover separate fingers from a standing character's welded hand surface."""

import re
import numpy as np
from mathutils import Vector


_DIGITS = ("thumb", "index", "middle", "ring", "pinky")
_ACCESSORY = re.compile(r"袖|手环|腕輪|腕饰|腕飾|手镯|披风|袖口|sleeve|bracelet|cuff|cape", re.I)


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _graph(points, ids, edges, height):
    # Rejoin UV/normal/material seams, including coincident glove layers.
    keys = np.rint((points[ids] - points[ids[0]]) / (height * 1e-5)).astype(np.int64)
    _, local, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    mapping = np.full(len(points), -1, dtype=np.int32)
    mapping[ids] = inverse
    e = mapping[edges]
    e = e[(e >= 0).all(axis=1) & (e[:, 0] != e[:, 1])]
    links = [set() for _ in local]
    for a, b in e.tolist():
        links[a].add(b)
        links[b].add(a)
    return points[ids[local]], links, inverse


def _branches(links, radius):
    """Sweep in from fingertips, keeping maxima that persist to a web."""
    owner = [-1] * len(links)
    live, peaks = {}, {}
    order = np.argsort(-radius).tolist()
    for i in order:
        roots = {owner[j] for j in links[i] if owner[j] >= 0}
        if not roots:
            live[i], peaks[i] = [i], {i: 0.}
            owner[i] = i
            continue
        main = max(roots, key=radius.__getitem__)
        owner[i] = main
        live[main].append(i)
        for root in roots - {main}:
            part = live.pop(root)
            if len(part) >= 8 and radius[root] - radius[i] > .007:
                peaks[main][root] = radius[i]
            others = peaks.pop(root)
            others.pop(root, None)
            peaks[main].update(others)
            for k in part:
                owner[k] = main
            live[main].extend(part)
    for root, component in live.items():
        if len(peaks[root]) < 5 or min(radius[component]) > .035:
            continue
        tips = sorted(peaks[root], key=lambda k: radius[k] - peaks[root][k], reverse=True)[:5]
        # Stop each flood just before it would join another finger.
        branches = []
        for tip in tips:
            low, high = 0., radius[tip]
            branch = {tip}
            for _ in range(10):
                level = (low + high) * .5
                seen, queue = {tip}, [tip]
                while queue:
                    for j in links[queue.pop()]:
                        if radius[j] > level and j not in seen:
                            queue.append(j)
                            seen.add(j)
                if any(j in seen for j in tips if j != tip):
                    low = level
                else:
                    high, branch = level, seen
            branches.append(np.array(sorted(branch)))
        if all(len(b) >= 8 for b in branches):
            yield np.array(component), np.array(tips), branches


def _chain(points, thumb):
    """Estimate a finger centreline from transverse bands of its surface."""
    center = points.mean(axis=0)
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    if axis @ center < 0:
        axis *= -1
    d = points @ axis
    length = np.ptp(d)
    if length < .007:
        return
    t = (d-d.min()) / length

    def section(u):
        delta = np.abs(t-u)
        selected = delta <= max(.085, np.partition(delta, 5)[5])
        projected = points[selected] + ((u - t[selected]) * length)[:, None] * axis
        return (projected.min(axis=0) + projected.max(axis=0)) * .5

    if thumb:
        base, knuckle, tip = section(.07), section(.52), section(.99)
        return np.array([.55 * base, base, knuckle, tip])
    # The web at the root of a finger is asymmetric. Project the first
    # complete rings back into the palm instead of using the cut boundary.
    base = section(.17) - .26 * length * axis
    return np.array([base, section(.38), section(.70), section(.99)])


def _solve(xyz, ids, edges, wrist, forward, height):
    points, links, inverse = _graph(xyz, ids, edges, height)
    local = (points-wrist) / height
    radius = np.linalg.norm(local, axis=1)
    for component, tips, branches in _branches(links, radius):
        if (np.min(radius[tips]) < .032 or np.max(radius[tips]) > .130
                or min(local[tips] @ forward) < .012):
            continue
        # The thumb splits closest to the wrist. Order the other four along
        # the palm, using the thumb to disambiguate the index and little finger.
        thumb = np.argmin([radius[b].min() for b in branches])
        four = np.delete(np.arange(5), thumb)
        dirs = local[tips[four]]
        along = _unit(dirs.mean(axis=0))
        across = dirs - (dirs @ along)[:, None] * along
        lateral = np.linalg.eigh(np.cov(across.T))[1][:, -1]
        if lateral @ local[tips[thumb]] > 0:
            lateral *= -1
        order = [thumb, *four[np.argsort(dirs @ lateral)]]
        chains = [_chain(local[branches[k]], i == 0) for i, k in enumerate(order)]
        if any(v is None for v in chains):
            continue
        chains = np.array(chains)
        span = np.linalg.norm(chains[1, 0] - chains[4, 0])
        if not .010 < span < .065 or np.min(np.linalg.norm(np.diff(chains, axis=1), axis=2)) < .001:
            continue
        owner = np.full(len(points), -2, dtype=int)
        owner[component] = -1
        for digit, k in enumerate(order):
            owner[branches[k]] = digit
        mask = owner[inverse] != -2
        return ids[mask], owner[inverse][mask], wrist + height * chains


def refine(points, materials, labels, joints, bones, faces):
    """Adjust HM08 hand bones in place. Leave ambiguous hands unchanged."""
    xyz = np.asarray(points, dtype=float)
    if len(xyz) < 80 or not len(faces):
        return {}
    height = np.ptp(xyz[:, 2])
    if height < 1e-6:
        return {}
    try:
        f = np.asarray(faces, dtype=np.int32)
        edges = np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2)
    except ValueError:
        edges = np.array([(face[i-1], v) for face in faces for i, v in enumerate(face)])
    blocked = np.isin(labels, [i for i, n in enumerate(materials) if _ACCESSORY.search(str(n))])
    hands = {}
    for side in (".L", ".R"):
        wrist = np.array(joints["wrist" + side])
        forward = _unit(wrist - np.asarray(joints["elbow" + side]))
        p = (xyz-wrist) / height
        ids = np.flatnonzero((np.linalg.norm(p, axis=1) < .135) & (p @ forward > -.014) & ~blocked)
        if len(ids) < 80:
            continue
        result = _solve(xyz, ids, edges, wrist, forward, height)
        if result is None:
            continue
        ids, owners, chains = result
        middle = chains[1:, 0].mean(axis=0)
        palms = wrist + .25 * (chains[1:, 0] - middle) + .11 * (middle - wrist)
        for digit, chain in enumerate(chains):
            if digit:
                bones[f"metacarpal{digit}" + side] = (Vector(palms[digit-1]), Vector(chain[0]))
            for k in range(3):
                bones[f"finger{digit+1}-{k+1}" + side] = (Vector(chain[k]), Vector(chain[k+1]))
        hands[side] = ids, owners, chains, palms, wrist
    return hands


def _smooth(v):
    t = np.clip(v, 0., 1.)
    return t*t*(3. - 2.*t)


def adjust(points, rows, hands):
    """Retain the wrist blend, then distribute each branch along its own FK chain."""
    if not hands:
        return rows
    # A nearest-surface transfer can give nearby wrist ornaments (even on
    # the same material) finger influences. Pool those weights at the wrist
    # before assigning digits exclusively to the recovered surface.
    replace = {}
    for side in hands:
        for name in _DIGITS:
            for k in range(1, 4):
                replace[f"CF-{name}.{k:02}" + side] = "DEF-hand" + side
            replace["CF-palm." + name + side] = "DEF-hand" + side
    for row in rows:
        for key in tuple(row):
            if key in replace:
                hand = replace[key]
                row[hand] = row.get(hand, 0.) + row.pop(key)
    for side, (ids, owners, chains, palms, wrist) in hands.items():
        xyz = np.asarray(points)[ids]
        hand = "DEF-hand" + side
        middle = chains[1:, 0].mean(axis=0) - wrist
        along = ((xyz - wrist) @ middle) / (middle @ middle)
        radius = np.linalg.norm(xyz - wrist, axis=1)
        width = np.linalg.norm(chains[1, 0] - chains[4, 0]) / 3
        # Share the palm between adjacent metacarpals only. Beyond the web,
        # graph ownership takes priority even if fingertips nearly touch.
        start = np.vstack((chains[0, 0], palms))
        ends = np.vstack((chains[0, 1], chains[1:, 0]))
        axis = ends - start
        u = ((xyz[:, None] - start) * axis).sum(axis=2) / (axis*axis).sum(axis=1)
        delta = xyz[:, None] - start - np.clip(u, 0., 1.)[:, :, None] * axis
        distance2 = (delta * delta).sum(axis=2)
        influence = np.exp(-(distance2 - distance2.min(axis=1)[:, None]) / (.45*width**2))
        influence[influence < .05] = 0.
        influence /= influence.sum(axis=1, keepdims=True)
        assigned = np.flatnonzero(owners >= 0)
        influence[assigned] = 0.
        influence[assigned, owners[assigned]] = 1.

        weights = {hand: 1. - _smooth((along - .24) / .58)}
        weights[hand][assigned] = 0.
        weights[hand] *= 1. - influence[:, 0] * _smooth(u[:, 0] + .2)
        for finger, name in enumerate(_DIGITS):
            chain = chains[finger]
            lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
            directions = np.diff(chain, axis=0) / lengths[:, None]
            mix = (1. - weights[hand]) * influence[:, finger]
            if finger:
                at_base = (xyz - chain[0]) @ directions[0]
                proximal = _smooth(.5 + at_base / (.78 * lengths[0]))
                # Ease out of the shared web before rotating an individual
                # finger. A hard ownership switch can stretch short web edges.
                web = radius[owners == finger].min()
                proximal *= _smooth((radius - web + .12 * lengths[0]) / (.54 * lengths[0]))
                weights["CF-palm." + name + side] = mix * (1. - proximal)
                mix = mix * proximal
            for k in range(3):
                if k < 2:
                    axis = _unit(directions[k]+directions[k+1])
                    d = (xyz - chain[k+1]) @ axis
                    lower = _smooth(.5 + d / (.40*(lengths[k]+lengths[k+1])))
                else:
                    lower = 0.
                weights[f"CF-{name}.{k+1:02}" + side] = mix * (1. - lower)
                mix = mix * lower

        blend = _smooth((along-.03) / .32)
        blend[assigned] = 1.
        keys = list(weights)
        channels = np.column_stack(list(weights.values()))
        for i in np.flatnonzero(blend > 0):
            j = int(ids[i])
            b = float(blend[i])
            row = {k: v*(1.-b) for k, v in rows[j].items()} if b < 1. else {}
            for k in np.flatnonzero(channels[i] > 1.e-6):
                key = keys[k]
                row[key] = row.get(key, 0.) + b * float(channels[i, k])
            total = sum(row.values())
            rows[j] = {k: v / total for k, v in row.items() if v}
    return rows
