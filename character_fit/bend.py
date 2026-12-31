"""Spread elbow, knee and wrist bends over adjoining Rigify segments."""

import numpy as np


def adjust(coords, rows, rig):
    """Rebalance only the adjacent pair, preserving each vertex's total mass."""
    xyz = np.asarray(coords, dtype=np.float64)
    height = np.ptp(xyz[:, 2])
    for side in (".L", ".R"):
        for upper, lower, end, fraction in (
            ("upper_arm", "forearm", "hand", .060),
            ("thigh", "shin", "foot", .105),
            ("forearm", "hand", None, .016),
        ):
            first, second = "DEF-" + upper + side, "DEF-" + lower + side
            bones = rig.data.bones
            start = bones[first if end else first + ".001"].head_local
            joint = bones[second].head_local
            tip = bones["DEF-" + end + side].head_local if end else bones[second].tail_local
            start, joint, tip = [np.array(rig.matrix_world @ p) for p in (start, joint, tip)]
            axis = tip - start
            span = np.linalg.norm(axis)
            width = min(height * fraction, .46 * np.linalg.norm(joint - start),
                        .46 * np.linalg.norm(tip - joint))
            if min(width, span) < 1e-8:
                continue
            # Project along the whole limb so the transition stays continuous
            # over its inner crease, including a slightly bent rest pose.
            t = np.clip(.5 + (xyz - joint) @ axis / (2 * width * span), 0., 1.)
            t = t * t * (3. - 2. * t)
            first += ".001"
            for i, row in enumerate(rows):
                if first not in row and second not in row:
                    continue
                total = row.pop(first, 0.) + row.pop(second, 0.)
                mix = float(t[i])
                if mix < 1.:
                    row[first] = total * (1. - mix)
                if mix > 0.:
                    row[second] = total * mix
    return rows
