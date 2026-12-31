"""Classify intact source polygons before the costume copy is cut.

Only geometry, material labels and the recovered joints are used here.
The result never changes the original mesh, materials or vertex groups.
"""
import re
import unicodedata

import numpy as np

from .costume_skin import _category, _islands


def _role(name):
    text = unicodedata.normalize("NFKC", str(name)).casefold().replace("_", " ")
    kind = _category(text)
    if kind in ("head", "face", "eye"):
        return "head"
    if kind == "shoe" or re.search(r"鞋|靴(?!下)|footwear|sneaker|sole\b", text):
        return "shoe"
    if kind == "skirt":
        return "skirt"
    if re.search(r"裤|褲|ズボン|trouser|pants?|shorts?|jeans|breeches", text):
        return "pants"
    if (kind in ("cape", "sleeve", "cuff", "coat", "sash", "accessory")
            or re.search(r"衣|衫|袍|背心|馬甲|服装|服裝|腰封|带|帶|吊袜|紧身服|护腕|護腕|手镯|"
                         r"シャツ|上着|リボン|ベルト|ブラウス|garment|cloth|blouse|shirt|"
                         r"vest|tunic|hoodie|sweater|pullover|outfit|corset|suit|underwear|"
                         r"garter|strap|band\b|trim\b|ornament|jewel|chain|clasp|\btop\b", text)):
        return "cloth"
    if kind == "leg" or re.search(r"脚|腳|thigh|shin|calf", text):
        return "leg"
    if re.search(r"肌|皮肤|皮膚|首|手|指|skin|neck|hand|finger|arm\b|glove|foot\b", text):
        return "skin"
    if kind == "body" or re.search(r"身|torso", text):
        return "body"
    return "unknown"


def _indices(collection, key):
    result = np.empty(len(collection), np.int32)
    collection.foreach_get(key, result)
    return result


def _overlays(ids, starts, degree, slots, eligible):
    """Match all corners, independent of winding, UV splits and vertex IDs."""
    result = np.zeros(len(slots), bool)
    for n in (3, 4):
        f = np.flatnonzero(eligible & (degree == n))
        if not len(f):
            continue
        corners = np.sort(ids[starts[f, None] + np.arange(n)], axis=1)
        _, g = np.unique(corners, axis=0, return_inverse=True)
        g = g.ravel()
        first = np.full(len(f), slots.max()+1, dtype=int)
        last = np.full(len(f), -1, dtype=int)
        np.minimum.at(first, g, slots[f])
        np.maximum.at(last, g, slots[f])
        result[f] = first[g] != last[g]
    return result


def _parts(ids, starts, degree, slots, protected):
    # Split the logical graph at material boundaries and at the edge of an
    # overlaid skin. A shoe and stocking can touch along their entire rim.
    layer = np.repeat(2*slots + protected, degree)
    key = layer.astype(np.int64) * (ids.max()+1) + ids
    _, node = np.unique(key, return_inverse=True)
    node = node.ravel()
    neighbour = np.roll(node, -1)
    neighbour[starts + degree - 1] = node[starts]
    roots = _islands(np.ones(node.max()+1, bool), np.column_stack((node, neighbour)))
    return roots[node[starts]]


def _touches(points, target, radius, fraction=0.):
    """Bounded nearest-point test for compact ornaments."""
    if not len(target):
        return False
    low, high = points.min(0)-radius, points.max(0)+radius
    target = target[((target >= low) & (target <= high)).all(1)]
    if not len(target):
        return False
    needed = max(1, int(np.ceil(fraction * len(points))))
    for i in range(0, len(points), 32):
        d = points[i:i+32, None] - target
        needed -= np.count_nonzero((np.einsum('ijk,ijk->ij', d, d) < radius**2).any(1))
        if needed <= 0:
            return True
    return False


def _palm(p, joints):
    # The arm cuff may surround the wrist. A replacement hand continues a
    # substantial distance beyond it, and includes the palm between them.
    for side in (".L", ".R"):
        wrist = joints["wrist"+side]
        axis = joints["hand"+side] - wrist
        span = np.linalg.norm(axis)
        if span <= 0:
            continue
        q = (p - wrist) / span
        t = q @ (axis/span)
        if (t.min() < .55 and t.max() > 1.2 and
                np.linalg.norm(q - axis/span, axis=1).min() < .62):
            return True
    return False


def classify(source, points, joints, materials=None):
    """Return bool per source polygon. True means separate, static clothing."""
    mesh = source.data
    static = np.zeros(len(mesh.polygons), dtype=bool)
    if not len(static):
        return static
    p = np.asarray(points, dtype=float)
    if p.shape != (len(mesh.vertices), 3) or not np.isfinite(p).all():
        raise ValueError("服装分层需要与原网格逐点对应的世界坐标。")
    slots = _indices(mesh.polygons, "material_index")
    names = [slot.name for slot in source.material_slots]
    roles, inferred, capes = [], [], []
    for i in range(int(slots.max())+1):
        original = names[i] if i < len(names) else ""
        hint = materials[i] if materials is not None and i < len(materials) else original
        role = _role(original)
        use_hint = role == "unknown" and hint != original
        roles.append(_role(hint) if use_hint else role)
        inferred.append(use_hint)
        if _category(hint if use_hint else original) == "cape":
            capes.append(i)
    roles, inferred = np.array(roles), np.array(inferred)
    role = roles[slots]
    static[:] = np.isin(role, ("skirt", "cloth", "pants"))
    needed = ("neck", "pelvis", "head") + tuple(
        k+s for s in (".L", ".R") for k in ("ankle", "knee", "wrist", "hand", "shoulder"))
    if not joints or not all(k in joints for k in needed):
        return static
    j = {k: np.asarray(joints[k], dtype=float) for k in needed}
    height = np.ptp(p[:, 2])
    leg = np.mean([np.linalg.norm(j["ankle"+s]-j["knee"+s]) for s in (".L", ".R")])
    if min(height, leg) <= 0:
        return static
    ankle = .5*(j["ankle.L"] + j["ankle.R"])
    neck, pelvis = j["neck"], j["pelvis"]
    starts = _indices(mesh.polygons, "loop_start")
    degree = _indices(mesh.polygons, "loop_total")
    corners = _indices(mesh.loops, "vertex_index")
    quantized = np.rint((p - pelvis) * (1.e6/height)).astype(np.int64)
    _, weld = np.unique(quantized, axis=0, return_inverse=True)
    ids = weld.ravel()[corners]
    eligible = np.isin(role, ("body", "skin", "leg")) | (inferred[slots] & (role == "pants"))
    paired = _overlays(ids, starts, degree, slots, eligible)
    static[paired] = False
    roots = _parts(ids, starts, degree, slots, paired)
    order = np.argsort(roots)
    blocks = np.split(order, np.flatnonzero(np.diff(roots[order])) + 1)
    # Gather vertex IDs by polygon membership, even when a shared vertex has
    # incident polygons with different materials.
    def vertices(faces):
        if not len(faces):
            return np.empty((0, 3), dtype=float)
        if (degree[faces] == 3).all():
            index = starts[faces, None] + np.arange(3)
        else:
            size = degree[faces]
            index = np.repeat(starts[faces]-np.cumsum(size)+size, size) + np.arange(size.sum())
        return p[np.unique(corners[index])]

    reach = abs(j["wrist.L"][0] - j["wrist.R"][0])
    mixed = set()
    # A material spanning an entire skinned layer may also carry independent
    # jewellery, neck cloth, stockings, shoe soles or belt decorations.
    for slot in np.unique(slots[paired]):
        if roles[slot] in ("body", "leg"):
            coverage = vertices(np.flatnonzero(paired & (slots == slot)))
            if np.ptp(coverage[:, 2]) > leg:
                mixed.add(slot)
    for slot in np.unique(slots[role == "body"]):
        if slot in mixed:
            continue
        current = vertices(np.flatnonzero(slots == slot))
        low, high = current[:, 2].min(), current[:, 2].max()
        if low < pelvis[2] - .55*leg or high < neck[2] - .3*leg:
            continue
        # A separately modelled chest and arms help distinguish the skin
        # from the garment atlas that also supplies the hands.
        other = vertices(np.flatnonzero((slots != slot) & np.isin(role, ("skin", "body"))))
        chest = other[(other[:, 2] > pelvis[2]) & (other[:, 2] < neck[2])]
        if len(chest) and _palm(current, j) and np.ptp(chest[:, 0]) > .7*reach:
            mixed.add(slot)
        elif (inferred[slot] and not _palm(current, j) and low < pelvis[2]+.10*leg
              and high > neck[2] and np.ptp(current[:, 0]) < .85*reach
              and np.any(roles == "pants") and len(other)):
            # A short central vest received the broad "Body" landmark role.
            mixed.add(slot)
    static[np.isin(slots, list(mixed)) & ~paired] = True
    for slot in np.flatnonzero(inferred & (roles == "leg")):
        v = vertices(np.flatnonzero(slots == slot))
        if len(v) and np.ptp(v[:, 2]) < .45*leg and v[:, 2].min() > ankle[2]+.15*leg:
            static[slots == slot] = True

    # A narrow anonymous skin decal can share a waist panel of the dress.
    # This rule is deliberately restricted to inferred roles.
    extra = inferred & (roles == "cloth")
    if extra.any():
        overlay = _overlays(ids, starts, degree, slots, extra[slots] | (role == "skirt"))
        for slot in np.unique(slots[extra[slots] & overlay]):
            which = slots == slot
            if overlay[which].all():
                v = vertices(np.flatnonzero(which))
                if (v[:, 2].min() > pelvis[2] and v[:, 2].max() < neck[2]
                        and np.ptp(v[:, 0]) < .35*reach):
                    static[which] = False
    # An unnamed ornament attached to a shawl often has its own texture.
    # Require a one-sided piece near a shoulder and contact with a named
    # cape. A generic unrecognized slot otherwise remains on the character.
    if capes and np.any(role == "unknown"):
        cape = vertices(np.flatnonzero(np.isin(slots, capes)))
        shoulder = abs(j["shoulder.L"][0] - j["shoulder.R"][0]) * .5
        for slot in np.unique(slots[role == "unknown"]):
            v = vertices(np.flatnonzero(slots == slot))
            x = v[:, 0] - pelvis[0]
            if (x.min()*x.max() > 0 and shoulder < np.abs(x).max() < .34*reach
                    and pelvis[2] < v[:, 2].min() < v[:, 2].max() < j["head"][2]
                    and _touches(v, cape, .022*leg, .025)):
                static[slots == slot] = True

    head = vertices(np.flatnonzero(role == "head"))
    foot, trims = [], []
    for faces in blocks:
        a = faces[0]
        if paired[a] or (slots[a] not in mixed and role[a] not in ("skirt", "cloth", "shoe")):
            continue
        v = vertices(faces)
        low, high = v.min(0), v.max(0)
        if slots[a] in mixed and _palm(v, j):
            static[faces] = False
            continue
        if (role[a] == "shoe" or (slots[a] in mixed and high[2] < ankle[2]+.16*leg
                and np.abs(v[:, 0]-ankle[0]).max() < .48*leg
                and np.abs(v[:, 1]-ankle[1]).max() < .60*leg)):
            static[faces] = False
            foot.append(v)
        elif (high[2] < ankle[2]+.13*leg and np.linalg.norm(high-low) < .34*leg
              and low[2] > ankle[2]-.20*leg):
            trims.append((faces, v))
        elif ((role[a] == "skirt" or slots[a] in mixed or low[2] > j["head"][2])
              and low[2] > neck[2]-.08*leg
              and high[2] > j["head"][2]-.015*leg and _touches(v, head, .025*leg, .70)):
            static[faces] = False
    if foot:
        shoes = np.vstack(foot)
        for faces, v in trims:
            # Require contact with an actual shoe. Long skirt hems and
            # panels extending to the ankle stay with the garment.
            if _touches(v, shoes, .007*leg, .04):
                static[faces] = False
    return static
