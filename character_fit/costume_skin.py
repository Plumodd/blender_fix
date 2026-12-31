"""Constrain projected weights on layered, costumed characters.

Uses labels, rest geometry, and optional mesh connectivity. No source rig,
vertex order, or source vertex groups are required.
"""
import re
import unicodedata

import numpy as np


_HEAD = "DEF-spine.006"
_CHEST = "DEF-spine.003"
_PELVIS = "DEF-spine"
_FINGERS = ("CF-thumb", "CF-index", "CF-middle", "CF-ring", "CF-pinky", "CF-palm")

# First match wins, so eye covers and lashes do not become moving pupils.
_RULES = (
    ("head", r"帽|头饰|頭飾|髮|髪|头发|发饰|发带|刘海|髻|眼罩|眼镜|耳饰|耳環|"
             r"hair|bangs|ponytail|headwear|headdress|headband|helmet|glasses|eyepatch|earring|\bhat\b"),
    ("face", r"白目|眼白|颜|顔|脸|臉|睫|眉|二重|眼皮|まぶた|照れ|口舌|舌|齿|歯|唇|"
             r"sclera|eyewhite|lash|brow|eyelid|face|blush|mouth|teeth|tooth|tongue|lip"),
    ("eye", r"目|眼球|眼珠|瞳|虹彩|眼睛|iris|pupil|eye"),
    ("cape", r"披风|披風|披肩|肩披|斗篷|マント|cape|shawl|cloak|mantle"),
    ("sleeve", r"袖|sleeve"),
    ("cuff", r"手环|手環|腕轮|腕飾|bracelet|wristband|cuff"),
    ("skirt", r"裙|スカート|skirt|dress|petticoat"),
    ("leg", r"腿|袜|襪|裤|褲|靴下|stocking|sock|trouser|pants|tights|leg"),
    ("shoe", r"鞋|靴|shoe|boot|sandal|heels?\b"),
    ("sash", r"^(带|飘带|飄帶|腰带|腰帶|緞帶|ribbon|sash)(?:[.0-9 ]*)$"),
    ("coat", r"外套|coat|jacket"),
    ("accessory", r"带|飾|饰|配件|链|金属|扣|花边|胸口|绳|蝴蝶结|马甲|"
                  r"accessor|buckle|ribbon|belt|button|pendant|necklace|brooch"),
    ("body", r"肌|体|體|首|皮肤|body|skin|neck"),
)


def _category(name):
    text = unicodedata.normalize("NFKC", name).casefold().replace("_", " ")
    return next((kind for kind, pattern in _RULES if re.search(pattern, text)), "")


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _hinge(t, span):
    """Slow the rotation right at the inner crease of a thick layer."""
    linear = np.clip(.5 + t / span, 0., 1.)
    return .70 * _smooth(linear) + .30 * linear


def _islands(mask, edges):
    """Return one representative vertex per connected component in the mask."""
    a, b = np.asarray(edges, dtype=np.intp).reshape(-1, 2).T
    valid = mask[a] & mask[b]
    a, b = a[valid], b[valid]
    parent = np.arange(len(mask))
    while len(a):
        lo, hi = np.minimum(parent[a], parent[b]), np.maximum(parent[a], parent[b])
        different = lo != hi
        if not different.any():
            break
        np.minimum.at(parent, hi[different], lo[different])
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
        a, b = a[different], b[different]
    return parent


def _connected_sides(x, mask, edges, points, joints):
    """A heel ornament may cross the midline even on a symmetric character."""
    side = x >= 0.
    if edges is None or not mask.any():
        return side
    parent = _islands(mask, edges)
    # Broad ornaments cross the other foot. Their centres are more reliable
    # than a single nearest point on the far edge. Narrow ribbons sometimes
    # hang almost entirely between shoes, so use the closest anchor there.
    count = np.maximum(np.bincount(parent), 1)
    vote = np.bincount(parent, np.sign(x)) / count
    mean = np.bincount(parent, x) / count
    span = abs(joints["ankle.L"][0] - joints["ankle.R"][0])
    confident = mask & ((np.abs(vote[parent]) > .55) | (np.abs(mean[parent]) > .19 * span))
    side[confident] = mean[parent[confident]] >= 0.
    near = mask & ~confident
    if near.any():
        distances = []
        for suffix in (".L", ".R"):
            squared = ((points[near] - joints["ankle" + suffix]) ** 2).sum(axis=1)
            dist = np.full(len(x), np.inf)
            np.minimum.at(dist, parent[near], squared)
            distances.append(dist[parent[near]])
        side[near] = distances[0] < distances[1]
    return side


def _arm_islands(kinds, xyz, edges, p):
    """Recover trim and separate sleeve layers packed on a body texture.

    Work in arm coordinates. A short piece entirely inside the sleeve tube
    can follow that arm even when it shares a material with the torso. Avoid
    changing a continuous coat or ribbon which runs down to the pelvis.
    """
    trim = np.isin(kinds, ("accessory", "sash", "skirt"))
    mask = trim | np.isin(kinds, ("body", "coat"))
    partial = np.zeros(len(xyz))
    if edges is None or not mask.any():
        return partial
    island = _islands(mask, edges)
    for side, sign in ((".L", 1.), (".R", -1.)):
        arm = p["shoulder" + side]
        axis = p["wrist" + side] - arm
        length = np.linalg.norm(axis)
        if length <= 1.e-6:
            continue
        direction = axis / length
        q = (xyz - arm) / length
        t = q @ direction
        radial = np.linalg.norm(q - t[:, None] * direction, axis=1)
        # Ignore the wrist skin and the palm. Only the outer layers of a
        # flared cuff should rotate with the forearm past the wrist.
        beyond = ((t <= 1.03) | (radial > .088)) & (t < 1.115)
        inside = (q[:, 0] * sign > .03) & (t > .025) & (radial < .26) & beyond
        reject = np.zeros(len(xyz), dtype=bool)
        reject[island[~inside]] = True
        kinds[mask & ~reject[island]] = "sleeve"
        # A bolero can attach to the back as well as the upper arm. Restrict
        # this transition to an island which actually extends along one arm,
        # otherwise nearby hair, a cape, or a high collar could get pulled.
        elbow, wrist = p["elbow" + side], p["wrist" + side]
        scale = max(np.linalg.norm(wrist - elbow), 1.e-6)
        outer = (xyz[:, 0] - arm[0]) * sign / scale
        distance = np.full(len(xyz), np.inf)
        for a, b in ((arm, elbow), (elbow, wrist)):
            v = b - a
            u = np.clip((xyz-a) @ v / max(v @ v, 1.e-12), 0., 1.)
            distance = np.minimum(distance, np.linalg.norm(xyz-a-u[:, None]*v, axis=1) / scale)
        eligible = ((xyz[:, 0] - p["pelvis"][0]) * sign > 0.)
        eligible &= (xyz[:, 2] < arm[2] + .35*scale) & (xyz[:, 2] > elbow[2] - .65*scale)
        spans = np.zeros(len(xyz), dtype=bool)
        spans[island[outer > .55]] = True
        spans[island[~eligible]] = False
        close = np.zeros(len(xyz), dtype=bool)
        close[island[distance < .32]] = True
        use = trim & (kinds != "sleeve") & (spans & close)[island]
        # The back panel of a cape can be sewn directly to a shoulder pad.
        # Fade out before the seam behind the joint.
        back = (xyz[use, 1] - arm[1]) / scale
        partial[use] = (_smooth(outer[use] / .24) * _smooth((.48-distance[use]) / .16)
                        * _smooth((.24 - back) / .18))
    return partial


def _store(rows, indices, channels):
    if not len(indices):
        return
    keys = list(channels)
    mass = np.column_stack([np.broadcast_to(v, (len(indices),)) for v in channels.values()])
    mass[mass < 1.e-6] = 0.
    mass /= mass.sum(axis=1, keepdims=True)
    for i, values in zip(indices.tolist(), mass.tolist()):
        rows[i] = {k: w for k, w in zip(keys, values) if w}


def _leg_channels(xyz, joints, side, layer=False):
    """Share the same knee, ankle and twist ramps across neighbouring layers."""
    hip, knee, ankle, ball, toe = (joints[k + side] for k in ("hip", "knee", "ankle", "ball", "toe"))
    thigh, shin = hip - knee, knee - ankle
    t = ((hip - xyz) @ thigh) / max(thigh @ thigh, 1.e-12)
    u = ((knee - xyz) @ shin) / max(shin @ shin, 1.e-12)
    axis = hip - ankle
    amount = ((knee - xyz) @ axis) / max(axis @ axis, 1.e-12)
    knee_mix = _hinge(amount, .40)
    thigh_mix, shin_mix = _smooth((t - .29) / .42), _smooth((u - .29) / .42)
    # A flowing hem follows the knee, never the rolling toe or ankle.
    foot = 0. if layer else _smooth((u - .83) / .23)
    forward = toe[:2] - ball[:2]
    toe_mix = _smooth(.5 + ((xyz[:, :2] - ball[:2]) @ forward) / max(forward @ forward, 1.e-12))
    return {
        "DEF-thigh" + side: (1. - knee_mix) * (1. - thigh_mix),
        "DEF-thigh" + side + ".001": (1. - knee_mix) * thigh_mix,
        "DEF-shin" + side: knee_mix * (1. - foot) * (1. - shin_mix),
        "DEF-shin" + side + ".001": knee_mix * (1. - foot) * shin_mix,
        "DEF-foot" + side: knee_mix * foot * (1. - toe_mix),
        "DEF-toe" + side: knee_mix * foot * toe_mix,
    }


def _upper(rows, idx, xyz, p, shoulder, kinds):
    """Continuous collar/waist transitions independent of nearest facial skin."""
    q = xyz[idx]
    z = q[:, 2]
    base, chest, neck, head = (p[k] for k in ("pelvis", "chest", "neck", "head"))
    spine = np.clip((z - base[2]) / max(chest[2] - base[2], 1.e-6), 0., 1.)
    channels = {}
    vertical = np.clip((z - neck[2]) / max(head[2] - neck[2], 1.e-6), -.5, 1.)
    # Shoulder accessories that extend to the neck are fastened to the
    # jacket. Skin shares the turn over both neck segments.
    turn = _smooth((vertical + .36) / 1.25)
    turn[np.isin(kinds[idx], ("accessory", "sash"))] = 0.
    for n, name in enumerate((_PELVIS, "DEF-spine.001", "DEF-spine.002", _CHEST)):
        channels[name] = (1. - turn) * _smooth(1. - np.abs(3. * spine - n))
    head_mix = _smooth((vertical - .09) / .78)
    channels[_HEAD] = turn * head_mix
    channels["DEF-spine.005"] = turn * (1.-head_mix) * head_mix
    channels["DEF-spine.004"] = turn * (1.-head_mix) ** 2
    old = [rows[i] for i in idx]
    _store(rows, idx, channels)
    # Keep shoulder/arm detail from projection only within the arm envelope.
    radius = np.abs(q[:, 0] - base[0])
    shoulder = max(shoulder, 1.e-6)
    blend = _smooth((radius / shoulder - .62) / .76)
    blend[np.isin(kinds[idx], ("accessory", "sash", "skirt"))] = 0.
    for i, row, amount in zip(idx, old, blend):
        if amount < 1.e-6:
            continue
        carry = {k: v * amount for k, v in row.items() if k.startswith(
                 ("DEF-shoulder", "DEF-upper_arm", "DEF-forearm", "DEF-hand") + _FINGERS)}
        remain = max(0., 1. - sum(carry.values()))
        carry.update({k: v * remain for k, v in rows[i].items() if v * remain > 1.e-10})
        rows[i] = carry


def _wrist(rows, idx, xyz, elbow, wrist, side):
    """Keep adjacent points on thick gloves/cuffs on the same wrist ramp."""
    axis = wrist - elbow
    t = ((xyz[idx] - wrist) @ axis) / max(axis @ axis, 1.e-12)
    blend = _smooth((t + .40) / .20) * (1. - _smooth((t - .12) / .18))
    hand = _smooth(.5 + t / .35)
    for j in np.flatnonzero(blend > 1.e-6):
        i = idx[j]
        row = {k: v * (1. - blend[j]) for k, v in rows[i].items() if blend[j] < 1.}
        for key, amount in (("DEF-hand" + side, hand[j]),
                            ("DEF-forearm" + side + ".001", 1. - hand[j])):
            if amount > 0.:
                row[key] = row.get(key, 0.) + float(amount * blend[j])
        rows[i] = row


def _coat_elbow(rows, xyz, idx, arm, elbow, wrist, side):
    """Widen an elbow ramp when the coat is thicker than the template arm.

    Preserve the aggregate mass of all four arm segments. This keeps the
    original shoulder and hand transitions on a one-piece jacket intact.
    """
    span = np.linalg.norm(wrist - arm)
    if not len(idx) or span < 1.e-6:
        return
    direction = (wrist - arm) / span
    local = (xyz[idx] - elbow) / span
    t = local @ direction
    radial = np.linalg.norm(local - np.outer(t, direction), axis=1)
    tube = (np.abs(t) < .42) & (radial < .26)
    around = radial[tube & (np.abs(t) < .14)]
    if len(around) < 8:
        return
    # A broader region prevents a concave cuff from inverting under dual
    # quaternion rotation. Limit the range to keep a distinct elbow.
    width = np.clip(4.1 * np.percentile(around, 90), .42, .64)
    ids, u = idx[tube], t[tube]
    bend = _hinge(u, width)
    upper, lower = _smooth((u + .36) / .22), _smooth((u - .14) / .22)
    channels = np.column_stack(((1.-bend)*(1.-upper), (1.-bend)*upper,
                                bend*(1.-lower), bend*lower))
    keys = ["DEF-" + k + side + suffix for k in ("upper_arm", "forearm")
            for suffix in ("", ".001")]
    strength = _smooth((.42 - np.abs(u)) / .10) * _smooth((.26 - radial[tube]) / .07)
    for i, w, values in zip(ids, strength, channels):
        row = rows[i]
        mass = sum(row.get(k, 0.) for k in keys)
        if mass <= 1.e-8:
            continue
        for key, v in zip(keys, values):
            val = row.get(key, 0.) * (1.-w) + v * w * mass
            if val > 0.:
                row[key] = float(val)
            else:
                row.pop(key, None)


def adjust(points, materials, labels, joints, rows, rig, native_face=False, edges=None):
    """Edit and return the projected rows for a merged, unrigged costume mesh."""
    xyz = np.asarray(points, dtype=float)
    labels = np.asarray(labels, dtype=np.intp)
    if labels.shape != (len(xyz),) or len(rows) != len(xyz):
        raise ValueError("服装材质、顶点与权重数量不匹配。")
    names = np.array([_category(m) for m in materials] + [""])
    kinds = names[np.where((labels >= 0) & (labels < len(materials)), labels, -1)]
    p = {k: np.asarray(v, dtype=float) for k, v in joints.items()}
    pelvis, head = p["pelvis"], p["head"]
    x, y, z = xyz.T
    hip, knee, ankle = ((p[k + ".L"] + p[k + ".R"]) * .5 for k in ("hip", "knee", "ankle"))
    height = max(hip[2] - knee[2], 1.e-6)
    width = max(abs(p["hip.L"][0] - p["hip.R"][0]) * .5, .12 * height)
    shoulder = abs(p["shoulder.L"][0] - p["shoulder.R"][0]) * .5
    radius = np.abs(x - pelvis[0])
    cut = hip[2] + .29 * height
    low = z < cut
    centre = radius < max(2.45 * width, .48 * height)

    # Several costume exporters pack the head, gloves, neck and legs into one
    # "body" slot, and some put shoe trims on the same sheet as a skirt.
    # A single trim atlas may cover both the dress and ornaments on the
    # head. Resolve whole islands, avoiding a hard weight cut across a mesh.
    ornaments = np.isin(kinds, ("skirt", "accessory", "sash"))
    if edges is not None and ornaments.any():
        island = _islands(ornaments, edges)
        low_z = np.full(len(x), np.inf)
        high_z = np.full(len(x), -np.inf)
        extent = np.zeros(len(x))
        np.minimum.at(low_z, island, z)
        np.maximum.at(high_z, island, z)
        np.maximum.at(extent, island, radius)
        high = ((low_z >= p["neck"][2] - .10 * height)
                & (high_z >= p["head"][2] - .05 * height)
                & (extent < 1.55 * shoulder))
        kinds[ornaments & high[island]] = "head"
    partial = _arm_islands(kinds, xyz, edges, p)
    solid_head = kinds == "head"
    if native_face:
        solid_head |= kinds == "face"
        solid_head |= ((kinds == "") & (z >= head[2]) & (np.abs(x - head[0]) < shoulder))
        for row in rows:
            for name in tuple(row):
                if name.startswith("CF-") and not name.startswith(_FINGERS):
                    row[_HEAD] = row.get(_HEAD, 0.) + row.pop(name)
    for i in np.flatnonzero(solid_head):
        rows[i] = {_HEAD: 1.}
    for side, left in ((".L", True), (".R", False)):
        name = "DEF-CF-eye" + side
        if rig.data.bones.get(name):
            for i in np.flatnonzero((kinds == "eye") & ((x >= head[0]) == left)):
                rows[i] = {name: 1.}

    # The cape hangs from the upper trunk. It should never rotate with a
    # nearby wrist or with a foot that happens to be closest to its hem.
    cape = kinds == "cape"
    for i in np.flatnonzero(cape):
        rows[i] = {_CHEST: 1.}
    arm_reach = abs(p["wrist.L"][0] - p["wrist.R"][0]) * .5
    sleeve = (radius > max(.56 * arm_reach, 1.6 * shoulder)) & (z > hip[2] - .08 * height)
    torso = ((~low | sleeve) & np.isin(kinds, ("body", "coat", "leg", "skirt", "accessory")))
    torso |= kinds == "sash"
    upper = torso if native_face else torso & ~((kinds == "body") & (z >= p["neck"][2]))
    _upper(rows, np.flatnonzero(upper), xyz, p, shoulder, kinds)

    for side, left in ((".L", True), (".R", False)):
        on_side = ((x >= pelvis[0]) == left)
        idx = np.flatnonzero((kinds == "cuff") & on_side)
        _store(rows, idx, {"DEF-forearm" + side + ".001": .83, "DEF-hand" + side: .17})
        idx = np.flatnonzero(((kinds == "sleeve") | (partial > 0.)) & on_side)
        prior = [(k, rows[k]) for k in idx if partial[k] > 0.]
        arm, elbow, wrist = (p[k + side] for k in ("shoulder", "elbow", "wrist"))
        wrist_area = (sleeve & on_side & np.isin(kinds, ("body", "coat"))
                      & (np.linalg.norm(xyz - wrist, axis=1) < .55 * np.linalg.norm(wrist - elbow)))
        _wrist(rows, np.flatnonzero(wrist_area), xyz, elbow, wrist, side)
        _coat_elbow(rows, xyz, np.flatnonzero((kinds == "coat") & on_side),
                    arm, elbow, wrist, side)
        axis = wrist - arm
        # Use a common bend plane for each layer of the same sleeve.
        # Limit the effect of draping cloth below the arm.
        axis[2] *= .76
        t = ((xyz[idx] - elbow) @ axis) / max(axis @ (wrist - arm), 1.e-12)
        bend = _smooth(.5 + t / .44)
        upper, lower = _smooth((t + .36) / .22), _smooth((t - .14) / .22)
        _store(rows, idx, {
            "DEF-upper_arm" + side: (1. - bend) * (1. - upper),
            "DEF-upper_arm" + side + ".001": (1. - bend) * upper,
            "DEF-forearm" + side: bend * (1. - lower),
            "DEF-forearm" + side + ".001": bend * lower,
        })
        for k, old in prior:
            w = partial[k]
            new = {key: val*w for key, val in rows[k].items()}
            for key, val in old.items():
                if w < 1.:
                    new[key] = new.get(key, 0.) + val * (1.-w)
            rows[k] = new

    skirt = np.isin(kinds, ("skirt", "coat", "accessory")) & low & ~torso
    trim = (skirt & (z <= ankle[2] + .12 * height) & (radius < 1.8 * width)
            & (y < ankle[1] + .23 * height))
    fitted = (low & centre & ~torso & np.isin(kinds, ("leg", "body", "shoe"))) | trim
    skirt &= ~trim
    mid = np.interp(z, [ankle[2], knee[2], hip[2]], [ankle[0], knee[0], hip[0]])
    dx = x - mid
    left = _connected_sides(dx, fitted & (z < hip[2] - .2 * height), edges, xyz, p)
    # Anchor at the waistband. Resolve the crotch gradually, leaving a single
    # side at each knee. A continuous skirt needs a wider blend than pants.
    for layer, region in ((False, fitted), (True, skirt)):
        idx = np.flatnonzero(region)
        if not len(idx):
            continue
        drop = (hip[2] - z[idx]) / height
        influence = _smooth((drop + .21) / .49)
        if layer:
            share = _smooth(.5 + dx[idx] / (3. * width))
            # Detached trains and broad ribbons should not whip around a leg.
            depth = np.abs(y[idx] - hip[1])
            free = _smooth((np.maximum(radius[idx] - width, depth) / height - .2) / .55)
            influence *= (1. - .82 * free) * (.65 + .35 * (2. * share - 1.) ** 2)
        else:
            blend = _smooth(.5 + dx[idx] / width)
            share = blend + (left[idx] - blend) * _smooth((drop - .18) / .25)
        channels = {_PELVIS: 1. - influence}
        for side, proportion in ((".L", share), (".R", 1. - share)):
            for key, mass in _leg_channels(xyz[idx], p, side, layer).items():
                channels[key] = mass * influence * proportion
        _store(rows, idx, channels)
    return rows
