"""Reference regions for *external* tests of the unskinned GLB fixtures.

Only this test reads artist-authored PMX weights and morph deltas. Coordinates
are in the Blender basis supplied by tools/pmx_fixture.py. All masks index the
unmerged GLB, including vertices duplicated at material boundaries.
"""

import re
from unicodedata import normalize

import numpy as np


def regions(reference) -> dict[str, np.ndarray]:
    """Return conservative, potentially overlapping regions. Missing = empty.

    hand includes fingers. index/middle etc. are distal fingertip samples.
    eye means the moving iris layers, not the usually head-weighted sclera.
    face covers the expressive facial surface. hair/cape/skirt are the parts
    with dedicated bone weights, excluding ambiguous rigid scalp/torso areas.
    """
    r = reference
    names = [normalize("NFKC", str(name)).lower() for name in r["names"]]
    bone = np.asarray(r["bones"])
    xyz = np.asarray(r["points"])
    ids = np.asarray(r["indices"])
    valid = (ids >= 0) & (ids < len(names))
    weights = np.where(valid, np.maximum(r["weights"], 0.), 0.)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    ids = np.where(valid, ids, len(names))
    order = np.asarray(r["order"], dtype=np.intp)
    children = [[] for _ in names]
    for child, parent in enumerate(r["parent"]):
        if 0 <= parent < len(names):
            children[parent].append(child)

    def mass(pattern, tree=False):
        """Sum influences first, including split weights across a whole chain."""
        match = re.compile(pattern).fullmatch
        stack = [i for i, name in enumerate(names) if match(name)]
        include = np.zeros(len(names) + 1, dtype=bool)
        while stack:
            i = stack.pop()
            if not include[i]:
                include[i] = True
                if tree:
                    stack.extend(children[i])
        return (include[ids] * weights).sum(axis=1)

    def empty():
        return np.zeros(len(xyz), dtype=bool)

    def pos(*keys):
        return next((bone[names.index(k)] for k in keys if k in names), None)

    def near(center, other, factor):
        if center is None or other is None:
            return empty()
        radius = factor * np.linalg.norm(other - center)
        return np.linalg.norm(xyz - center, axis=1) < radius

    masks = {}
    pelvis = mass("下半身|腰")
    for side, jp in ((".L", "左"), (".R", "右")):
        # The D chains often carry all leg deformation. The ordinary leg
        # bones in the same file can have precisely zero weight.
        hip = pos(jp + "足d", jp + "足")
        knee = pos(jp + "ひざd", jp + "ひざ", jp + "膝")
        elbow = pos(jp + "ひじ", jp + "肘")
        upper = mass(jp + r"腕(?:捩\d*|補助)?")
        lower = mass(jp + r"(?:(?:ひじ|肘)(?:補助)?|手捩\d*)")
        thigh = mass(jp + r"足d?")
        calf = mass(jp + r"(?:ひざ|膝)(?:d|補助)?")
        masks["hip" + side] = near(hip, knee, .28) & (thigh >= .18) & (thigh + pelvis >= .75)
        masks["knee" + side] = near(knee, hip, .21) & (thigh + calf >= .75)
        masks["elbow" + side] = near(elbow, pos(jp + "腕"), .34) & (upper + lower >= .75)
        masks["hand" + side] = mass(jp + "手首", tree=True) >= .80
        masks["foot" + side] = mass(jp + r"(?:足首d?|足先ex|つま先)", tree=True) >= .80
        masks["eye" + side] = mass(jp + r"目(?:先)?", tree=True) >= .80
        # Finger end markers themselves are usually unweighted. Take the
        # distal segment, then keep the half closer to the end marker.
        for key, label in (("thumb", "親指"), ("index", "人指"), ("middle", "中指"),
                           ("ring", "薬指"), ("pinky", "小指")):
            stem = jp + label
            distal = stem + ("2" if key == "thumb" else "3")
            start, end = pos(distal), pos(stem + "先")
            tip = mass(distal + "|" + stem + "先", tree=True) >= .70
            if start is not None and end is not None:
                axis = end - start
                tip &= np.einsum("ij,j->i", xyz - start, axis) >= .5 * np.dot(axis, axis)
            masks[key + side] = tip

    # Distinguish a cape from shawls, coat tails and the back of a skirt.
    # In these PMX files F/F2 are the long hair chains attached to the head.
    cloth = {
        "hair": r".*(?:hair|髮|髪|頭髪|头发).*|[左右](?:f2?|qf)_\d+_\d+",
        "cape": r"(?:h?pf)_\d+_\d+|.*(?:cape|披風|披风|マント).*",
        "skirt": r"(?:後|后)?q_\d+_\d+|.*(?:skirt|スカート|裙).*",
        "shawl": r"[左右]?pj_\d+_\d+",
        "coattail": r"[左右]hb_\d+_\d+",
        "ribbon": r"[左右](?:hema_\d+|qd_\d+_\d+)",
        "sleeve": r"[左右]x_\d+_\d+|.*(?:sleeve|cuff|袖).*",
        "hat": r".*(?:hat|帽).*",
    }
    for label, pattern in cloth.items():
        masks[label] = mass(pattern) >= .60

    # Here lips, lids and tongue share the same head bone. Distinguish them
    # using the original artist's nonzero morph support, never GLB output.
    targets = [normalize("NFKC", str(k)) for k in r.get("targets", ())]
    deltas = r.get("delta")
    head = mass("頭|头") >= .80

    def affected(pattern):
        selected = empty()
        if deltas is not None:
            for i, name in enumerate(targets):
                if re.fullmatch(pattern, name):
                    delta = deltas[i]
                    selected |= np.einsum("ij,ij->i", delta, delta) > 1e-12
        return selected & head

    masks["teeth"] = mass(r"(?:歯|齿|齒)[上下]") >= .80
    masks["tongue"] = affected("舌広げ") | (mass(r".*(?:舌|tongue).*") >= .80)
    masks["mouth"] = affected(r"[あいうえおんワω]\d*|口.*|にやり\d*") & ~masks["tongue"]
    lids = affected("まばたき|ウィンク.*")
    for side, jp, sign in ((".L", "左", 1), (".R", "右", -1)):
        eye = pos(jp + "目", jp + "目先")
        center = pos("頭", "头")
        masks["lid" + side] = empty()
        if center is not None and eye is not None:
            masks["lid" + side] = lids & ((xyz[:, 0] - center[0]) * sign > 0.)
    brows = affected("真面目|困る|にこり|怒り|恥ずかしい|上|下|前")
    masks["face"] = masks["mouth"] | lids | brows
    return {key: mask[order] for key, mask in masks.items()}
