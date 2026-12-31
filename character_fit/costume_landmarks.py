"""Surface landmarks for standing, clothed A/T poses, independent of any rig."""

import re

import numpy as np


def _material(name):
    name = str(name).casefold()
    if re.search(r"披|裙|髮|发|髪|飾|饰|配件|头巾|帽|带|链|绳|扣|背包|武器|リボン|"
                 r"スカート|マント|ケープ|cape|cloak|skirt|dress|hair|hat|belt|ribbon|"
                 r"ornament|accessor|weapon|wing|tail|metal|jewel|bracelet|手环", name):
        return "extra"
    if re.search(r"颜|顔|臉|脸|(?<![a-z])face", name):
        return "face"
    if re.search(r"袜|靴下|腿|脚|sock|stocking|thigh|leg", name):
        return "leg"
    if re.search(r"鞋|靴|shoe|boot|sole|heel", name):
        return "shoe"
    if re.search(r"肌|皮肤|皮膚|skin|手|hand|glove|arm", name):
        return "skin"
    if re.search(r"体|體|身|body|torso|素肌", name):
        return "body"
    if re.search(r"裤|褲|ズボン|pant|short|trouser", name):
        return "pants"
    if re.search(r"上衣|马甲|外套|シャツ|coat|jacket|shirt|vest|suit", name):
        return "coat"
    if re.search(r"袖|sleeve", name):
        return "sleeve"
    return "other"


def _limits(points):
    if len(points) >= 60:
        return np.percentile(points, [2, 98], axis=0)
    return points.min(axis=0), points.max(axis=0)


def _middle(points):
    a, b = _limits(points)
    return .5 * (a + b)


def _slice(p, values, station, half_width):
    if not len(p):
        raise ValueError("身体截面缺失，请手动调整定位点。")
    d = np.abs(values - station)
    if (d <= half_width).sum() >= 8:
        return p[d <= half_width]
    return p[np.argsort(d)[:12]]


def _arm(p, kinds, center_y):
    # Remove draped sleeves if an underlying arm/glove is available. The
    # lateral distribution of the upper chest locates the axillary boundary.
    x, y, z = p.T
    eligible = (x > 0.) & (z > .36) & (z < 1.04) & (np.abs(y - center_y) < .22)
    body = eligible & np.isin(kinds, ("body", "skin", "coat"))
    if np.count_nonzero(body & (x > .18)) < 30:
        body = eligible & (kinds != "extra")
    arm = p[body]
    if len(arm) < 40 or arm[:, 0].max() < .16:
        raise ValueError("无法找到手臂，请检查是否为向两侧张开的 A 或 T 姿势。")
    shoulder_band = arm[(arm[:, 2] > .875) & (arm[:, 2] < .96)]
    if len(shoulder_band) < 12:
        raise ValueError("肩部缺少可识别的人体表面，请手动调整定位点。")
    stations = np.linspace(.037, .125, 30)
    thickness = []
    for station in stations:
        sl = _slice(shoulder_band, shoulder_band[:, 0], station, .005)
        a, b = _limits(sl[:, 1])
        thickness.append(b - a)
    thickness = np.asarray(thickness)
    chest_depth = np.median(thickness[:6])
    cuts = np.flatnonzero(thickness < .70 * chest_depth)
    sx = .085
    if len(cuts):
        # A large discontinuity is often bare skin. A thick sleeve pushes the
        # boundary inwards, so move the estimated arm root slightly outwards.
        edge = cuts[0]
        sleeve = np.median(thickness[edge:edge + 3]) / chest_depth
        sx = stations[edge] * np.clip(.76 + .42 * sleeve, .90, 1.06)
    sx = np.clip(sx, .062, .115)
    # Follow the reach in 3D. Estimating the axis from the distal hand avoids
    # assuming horizontal arms, and ignores collars and hanging coat tails.
    distal = arm[arm[:, 0] >= np.percentile(arm[:, 0], 99)]
    tip = _middle(distal)
    shoulder = np.array([sx, center_y, .935])
    for iteration in range(2):
        axis = tip - shoulder
        reach = np.linalg.norm(axis)
        if not .16 < reach < .75:
            raise ValueError("手臂跨度异常，请去除手持道具或调整定位点。")
        axis /= reach
        along = (arm - shoulder) @ axis
        radial = arm - shoulder - np.outer(along, axis)
        ok = (np.linalg.norm(radial, axis=1) < .065) & (arm[:, 0] > sx)

        if ok.sum() < 20:
            raise ValueError("手臂截面不足，请检查姿势和服装材质。")
        samples, distances = radial[ok], along[ok]

        def section(t, margin=.035):
            return _slice(samples, distances, t * reach, margin * reach)

        def offset(t):
            return _middle(section(t))

        if not iteration:
            offsets = np.array([offset(t) for t in (.16, .24, .32, .4)])
            delta = np.median(offsets, axis=0)
            shoulder[1] += 1.18 * delta[1]
            shoulder[2] += .65 * delta[2]

    # Search for narrow sections at the hinge and wrist. A billowing sleeve
    # can hide the actual joint; don't chase its hem in that case.
    def narrow(t, span):
        levels = np.linspace(t - span, t + span, 11)
        sizes = []
        for level in levels:
            a, b = _limits(section(level, .023))
            sizes.append(np.linalg.norm(b - a))
        k = int(np.argmin(sizes))
        if k in (0, len(levels) - 1) or max(sizes) > .30 * reach:
            return t
        return .5 * (t + levels[k])

    elbow = narrow(.38, .063)
    wrist = narrow(.74, .055)
    result = {"shoulder": shoulder}
    for key, t in (("elbow", elbow), ("wrist", wrist), ("hand", .5 * (1 + wrist))):
        result[key] = shoulder + axis * (reach * t) + .80 * offset(t)
    return result


def _sparse_hinge(side, hip, knee, ankle):
    """Infer the height of a low-poly hinge from rows either side of the fold."""
    length = min(np.linalg.norm(knee-hip), np.linalg.norm(ankle-knee))
    near = side[np.abs(side[:, 2]-knee[2]) < .115*length]
    if len(near) < 12:
        return knee[2]
    radius = .5*np.ptp(near[:, 1])
    if not .055*length < radius < .18*length:
        return knee[2]
    centre = .5*(near[:, 0].min()+near[:, 0].max())
    band = side[(np.abs(side[:, 0]-centre) < .36*radius)
                & (np.abs(side[:, 2]-knee[2]) < 1.55*radius)]

    def levels(mask):
        z = np.sort(band[mask, 2])
        groups = np.split(z, np.flatnonzero(np.diff(z) > .08*radius)+1)
        return np.array([.5*(v[0]+v[-1]) for v in groups if len(v)])

    front = levels(band[:, 1] < knee[1]-.56*radius)
    rear = levels(band[:, 1] > knee[1]+.52*radius)
    if len(front) < 3 or len(rear) < 3 or np.median(np.diff(front)) <= .30*radius:
        return knee[2]
    gap = np.diff(rear)
    dist = abs(.5*(rear[1:]+rear[:-1])-knee[2])
    valid = (dist < .65*radius) & (gap > .50*radius) & (gap < 1.10*radius)
    if not valid.any():
        return knee[2]
    i = int(np.argmax(np.where(valid, gap, -np.inf)))
    a, b = rear[i:i+2]
    rows = front[(front > a) & (front < b)]
    if (len(rows) < 2 or not rows[0] < .5*(a+b) < rows[-1]
            or np.max(np.diff(rows)) > .75*radius):
        return knee[2]
    # The lower posterior edge is the compression lip. Give two or more
    # independent front rows more leverage than that single posterior row.
    target = .75*np.median(rows) + .25*a
    return target if .12*radius < abs(target-knee[2]) < .45*radius else knee[2]


def _leg(side, hip_z):
    if len(side) < 30 or side[:, 2].min() > .05:
        raise ValueError("无法辨认鞋底与腿部轮廓，请检查角色是否完整。")
    z = side[:, 2]
    foot = side[z < .065]
    front, back = np.percentile(foot[:, 1], [.5, 99.5])
    if back - front < .025:
        raise ValueError("脚部厚度异常，请检查角色朝向。")

    def sole(t):
        y = front + (back - front) * t
        p = _middle(_slice(foot, foot[:, 1], y, .05 * (back - front)))
        p[1] = y
        return p

    def joint(height, width):
        p = _middle(_slice(side, z, height, width))
        p[2] = height
        return p

    heel = sole(.97)
    heel[2] = 0.
    # The instep recedes towards the lower shin above the toes. This also
    # allows the ankle height to respond to heels and thick shoe soles.
    shin = _slice(side, z, .12, .022)
    shin_front = _limits(shin)[0][1]
    threshold = shin_front + .10 * (front - shin_front)
    levels = np.linspace(.038, .11, 20)
    contour = [_limits(_slice(side, z, t, .008))[0][1] for t in levels]
    crossing = np.flatnonzero(np.asarray(contour) > threshold)
    ankle_z = levels[crossing[0]] if len(crossing) else .07
    ankle = joint(.58 * ankle_z + .42 * .075, .012)
    ankle[1] = .5 * ankle[1] + .25 * (_middle(shin)[1] + front + .8 * (back - front))
    # A heel ornament can sit well behind the Achilles tendon. Limit
    # its leverage using the lower shin, above the top of the shoe.
    shaft = _slice(side, z, .128, .014)
    lo, hi = _limits(shaft)
    ankle[1] = np.clip(ankle[1], .55*lo[1] + .45*hi[1], .35*lo[1] + .65*hi[1])
    hip = joint(hip_z - .024, .027)
    hip[2] = hip_z
    # The posterior contour curves forward where the calf meets the knee.
    # Search for this transition near mid-leg without relying on a thigh gap.
    mid = .5 * (ankle[2] + hip[2])
    levels = np.linspace(mid - .065, mid + .065, 21)
    back_line = np.array([_limits(_slice(side, z, t, .016))[1][1] for t in levels])
    delta = np.median(back_line[:4]) - np.percentile(back_line[-7:], 20)
    knee_z = mid
    if delta > .008:
        drop = np.flatnonzero(back_line < np.median(back_line[:4]) - .79 * delta)
        if len(drop):
            knee_z = .55 * mid + .45 * levels[drop[0]]
    knee = joint(knee_z, .023)
    # A sculpted patella often has multiple short support rows on the
    # front and just one long quad on the popliteal side. The centre of
    # the bounding box then puts the hinge too close to the kneecap.
    section = np.unique(side[(np.abs(z-knee_z) < .033)
                             & (np.abs(side[:, 0]-knee[0]) < .04)], axis=0)
    if len(section) > 20:
        low, high = _limits(section)
        radius = (high[1] - low[1]) * .5
        if .018 < radius < .056:
            near = (section - knee) / radius
            front_rows = near[(np.abs(near[:, 0]) < .39) & (near[:, 1] < -.65), 2]
            count = len(np.unique(np.rint(front_rows * 8)))
            relief = np.clip((count - 5.) / 4., 0., 1.)
            knee[1] += .115 * radius * relief
            knee[2] += .143 * radius * relief
    knee[2] = _sparse_hinge(side, hip, knee, ankle)
    # Use a sagittal bend plane for nearly straight legs. A lateral
    # displacement of a few millimetres can otherwise yaw the IK knee.
    axis = hip - ankle
    span = np.linalg.norm(axis)
    axis = axis / max(span, 1.e-9)
    rear = np.array([0., 1., 0.]) - axis * axis[1]
    rear /= max(np.linalg.norm(rear), 1.e-9)
    centre = hip + axis * (axis @ (knee - hip))
    knee = centre - rear * max(.010 * span, (centre - knee) @ rear)
    return dict(ankle=ankle, hip=hip, knee=knee, heel=heel,
                ball=sole(.25), toe=sole(.025))


def detect_costume(points, materials, labels):
    """Estimate 25 joints from world-space vertices and per-vertex material IDs.

    +X is the model's left, -Y forward, +Z up. Ratios are relative to the
    floor-to-chin distance, which is less sensitive to hats and elevated hair.
    """
    p = np.asarray(points, dtype=np.float64)
    ids = np.asarray(labels)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 80 or not np.isfinite(p).all()
            or ids.shape != (len(p),) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= len(materials)):
        raise ValueError("请检查人物网格和每个顶点的材质编号。")
    kinds = np.array([_material(name) for name in materials])[ids]
    face = p[kinds == "face"]
    if len(face) < 30:
        raise ValueError("未识别人脸材质，请手动调整定位点。")
    a, b = face.min(axis=0), face.max(axis=0)
    mid_x = .5 * (a[0] + b[0])
    core = np.isin(kinds, ("skin", "body", "leg", "shoe", "pants"))
    if not core.any():
        raise ValueError("未识别身体或腿部材质，请手动调整定位点。")
    floor = p[core, 2].min()
    height = a[2] - floor
    if height <= 0. or not .045 < (b[0] - a[0]) / height < .37:
        raise ValueError("未找到有效的下颌或足底轮廓，请手动调整定位点。")
    origin = np.array([mid_x, a[1], floor])
    p = (p - origin) / height
    face_width = (b[0] - a[0]) / height
    head_y = .66 * face_width
    x, y, z = p.T
    legs = p[core & (z < .79) & (np.abs(x) < .135) & (np.abs(y - head_y) < .115)]
    midline = legs[(np.abs(legs[:, 0]) < .0025) & (legs[:, 2] > .41), 2]
    if len(legs) < 60:
        raise ValueError("未找到腿部截面，请检查下半身和材质。")
    # Locate the hip behind the leg separation. If trousers or touching legs
    # obscure this, use the rear silhouette of the upper thighs.
    if len(midline) and .535 < midline.min() < .67:
        crotch = midline.min()
        thigh = _slice(legs, legs[:, 2], crotch - .015, .022)
        width = np.percentile(np.abs(thigh[:, 0]), 96)
        hip_z = crotch + np.clip(.43 * width, .025, .065)
    else:
        levels = np.linspace(.57, .72, 24)
        backs = [np.percentile(_slice(legs, legs[:, 2], t, .017)[:, 1], 95)
                 for t in levels]
        hip_z = np.mean(levels[np.asarray(backs) >= np.percentile(backs, 85)])
    out = {}
    for suffix, sign in ((".L", 1.), (".R", -1.)):
        mirror = np.array([sign, 1., 1.])
        joints = _arm(p * mirror, kinds, head_y)
        joints.update(_leg(legs[legs[:, 0] * sign > 0] * mirror, hip_z))
        out.update({name + suffix: value * mirror for name, value in joints.items()})
    hip_y = .5 * (out["hip.L"][1] + out["hip.R"][1])
    shoulder_center = .5 * (out["shoulder.L"] + out["shoulder.R"])
    neck = shoulder_center + np.array([0., -.008, .22 * face_width])
    spine = p[(core | (kinds == "coat")) & (np.abs(x) < .065)
              & (np.abs(y - hip_y) < .09)]

    def spine_joint(t):
        level = hip_z + t * (shoulder_center[2] - hip_z)
        sl = _slice(spine, spine[:, 2], level, .02)
        y_mid = np.mean(np.percentile(sl[:, 1], [4, 96]))
        return np.array([0., .75 * y_mid + .25 * hip_y, level])

    out.update(pelvis=spine_joint(.21), chest=spine_joint(.61),
               neck=neck, head=np.array([0., head_y, 1.02]),
               top=np.array([0., head_y, 1. + (b[2] - a[2]) / height]))
    return {name: pos * height + origin for name, pos in out.items()}
