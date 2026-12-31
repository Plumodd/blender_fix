"""Infer broad landmark roles from anonymous per-vertex groups, Z up, -Y forward."""
import numpy as np


def infer_materials(points, labels):
    """Return temporary slot names for detect_costume. No metadata is needed."""
    p = np.asarray(points, dtype=float)
    idx = np.asarray(labels)
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or idx.shape != (len(p),)
            or not np.isfinite(p).all() or not np.issubdtype(idx.dtype, np.integer)
            or idx.min() < 0 or idx.max() > 32767 or np.ptp(p[:, 2]) <= 0):
        raise ValueError("顶点或材质分组无效。")
    # Slot number only routes the result, never used as a feature.
    order = np.argsort(idx)
    slots, first = np.unique(idx[order], return_index=True)
    if len(slots) < 3:
        raise ValueError("独立材质组不足。")
    p = (p - p.min(0)) / np.ptp(p[:, 2])
    groups = np.split(p[order], first[1:])
    lo = np.array([g.min(0) for g in groups])
    hi = np.array([g.max(0) for g in groups])
    centers = .5 * (lo + hi)
    spans = hi - lo
    axis_x = np.median(centers[:, 0])
    # A face is a compact, roughly vertical patch enclosing smaller features
    # (mouth, eyes, eyebrows). Hair/hat layers are often wider or further back.
    scores = []
    for g, a, b, c, (w, d, h) in zip(groups, lo, hi, centers, spans):
        if (a[2] < .57 or abs(c[0] - axis_x) > .28 * w
                or not .045 < w < .25 or not .055 < h < .26
                or not .13 < d / w < 1.4):
            scores.append(-np.inf)
            continue
        inner = ((np.abs(centers[:, 0] - c[0]) < w * .5)
                 & (centers[:, 2] > a[2]) & (centers[:, 2] < b[2])
                 & (centers[:, 1] > a[1] - .02 * w) & (centers[:, 1] < c[1] + .1 * w)
                 & (spans[:, 0] < w) & (spans[:, 2] < h * .5))
        central = np.abs(g[:, 0] - c[0]) < .18 * w
        if not central.any():
            scores.append(-np.inf)
            continue
        chin = (g[central, 2].min() - a[2]) / h
        nose = (g[central, 1].min() - a[1]) / w
        # The nose is near the lower-middle of the facial patch. A neck or
        # back-of-head patch tends to have most vertices behind its midpoint.
        tip = g[central][np.argmin(g[central, 1])]
        nose_height = (tip[2] - a[2]) / h
        rear = max(0., (np.median(g[:, 1]) - c[1]) / d)
        scores.append(np.log1p(inner.sum()) - abs(np.log(h / w)) - abs(d / w - .65)
                      - 3 * chin - 3 * nose - 6 * abs(c[0] - axis_x) / w
                      - 2 * abs(nose_height - .38) - 3 * rear)
    if max(scores) < .35:
        raise ValueError("独立分组中未找到可信的人脸轮廓。")
    face = int(np.argmax(scores))
    x0 = centers[face, 0]
    y0 = lo[face, 1] + .65 * spans[face, 0]
    height = lo[face, 2]  # floor to chin, ignoring hair and hats
    names = ["Accessory"] * (int(slots.max()) + 1)
    for i, (slot, g) in enumerate(zip(slots, groups)):
        if i == face:
            names[slot] = "Face"
            continue
        x, y, z = ((g - [x0, y0, 0.]) / height).T
        x = np.abs(x)
        bottom, top = z.min(), z.max()
        # Groups with geometry close to the floor, extending up narrow shins,
        # can also include a whole body and its arms in one shared texture.
        shin = (z > .09) & (z < .36)
        narrow_shin = (shin.any() and np.percentile(x[shin], 95) < .13
                       and np.percentile(np.abs(y[shin]), 95) < .105)
        near = np.abs(y) < .135
        central = (x.max() < .14 and near.mean() > .92)
        if bottom < .065 and top < .2 and central:
            names[slot] = "Shoe"
        elif bottom < .17 and top > .25 and narrow_shin:
            names[slot] = "Body" if top > .87 else "Leg"
        elif central and .27 < bottom < .61 and top > .61 and np.ptp(z) > .16:
            names[slot] = "Pants"
        elif (central and bottom < .8 and .9 < top < 1.1
              and np.ptp(z) > .12 and y.min() < 0 < y.max()):
            names[slot] = "Body"
        else:
            # A hand or sleeve reaches laterally while staying in front of
            # the back of the arm. A broad, trailing sheet usually does not.
            outside = x > .19
            if not outside.any() or x.max() < .24:
                continue
            limb = (outside & (z > .45) & (z < 1.05) & (np.abs(y) < .065))
            if limb.sum() < .90 * outside.sum() or np.ptp(x[limb]) < .048:
                continue
            names[slot] = "Coat" if bottom < .48 else "Body"
    if not ("Body" in names or "Coat" in names):
        raise ValueError("无法从材质分组识别双臂与躯干。")
    body_mask = np.isin(np.array(names)[idx], ("Leg", "Shoe", "Body", "Pants"))
    if not np.any(body_mask & (p[:, 2] < .12 * height)):
        raise ValueError("无法从材质分组识别下半身。")
    return names


def skin_layers(points, labels, hints, joints, blink_slots=()):
    """Refine broad groups using the recovered head, arm and foot locations.

    The returned tokens are internal only. Preserve the actual slot order,
    material names and shader data. An eyelid affected by the blink key must
    never be treated as the independently rotating iris behind it.
    """
    names = list(hints)
    face = points[labels == names.index("Face")]
    a, b = face.min(0), face.max(0)
    width = max(b[0] - a[0], 1.e-6)
    chin = a[2]
    center = .5 * (a[0] + b[0])
    neck, pelvis = joints["neck"], joints["pelvis"]
    arm = abs(joints["shoulder.L"][0] - center)
    reach = abs(joints["wrist.L"][0] - center)
    thigh = np.linalg.norm(joints["hip.L"] - joints["knee.L"])
    forearm = np.linalg.norm(joints["elbow.L"] - joints["wrist.L"])
    for k, role in enumerate(names):
        if role != "Accessory":
            continue
        v = points[labels == k]
        if not len(v):
            continue
        x, y, z = v.T
        x = x - center
        radius = np.abs(x)
        low, high = z.min(), z.max()
        if low >= chin - .02 * width:
            rel_z = np.mean(z - chin) / (b[2] - chin)
            iris = (k not in blink_slots and .26 < rel_z < .64
                    and .05 * width < radius.min() and radius.max() < .42 * width
                    and y.max() < a[1] + .48 * width and np.ptp(z) < .33 * width)
            feature = (k in blink_slots or (radius.max() < .52*width
                       and high <= b[2] and y.max() < a[1] + .53*width))
            names[k] = "Iris" if iris else "Face" if feature else "Hair"
        elif (high >= b[2] or
              (high >= chin + .63 * (b[2]-chin) and low > neck[2] - .42 * width)):
            # A neck patch is usually narrow and reaches just below the chin.
            neck_patch = low > neck[2] and radius.max() < .66 * width
            names[k] = "Body" if neck_patch else "Hair"
        elif (low > neck[2] - .65*width and high > neck[2] - .15*width
              and y.max() < a[1] + .40*width and radius.min() > .16*width):
            names[k] = "Hair"
        elif (radius.max() < .45 * thigh and high < joints["knee.L"][2]
              and low > joints["ankle.L"][2]):
            names[k] = "Leg"
        elif (radius.min() > .82 * reach and np.max(np.minimum(
                np.linalg.norm(v - joints["wrist.L"], axis=1),
                np.linalg.norm(v - joints["wrist.R"], axis=1))) < .39 * forearm):
            names[k] = "Cuff"
        elif (radius.min() > arm and radius.max() > .92 * reach
              and low > pelvis[2] - .8 * thigh and high > joints["elbow.L"][2]):
            names[k] = "Sleeve"
        elif ((y.min() > neck[1] + .10 * width and radius.max() > .56 * reach)
              or (radius.max() > 1.3 * reach and low < pelvis[2])
              or (y.max() < neck[1] - .4 * width and high > joints["chest"][2]
                  and low < pelvis[2])):
            names[k] = "Cape"
        elif low < pelvis[2] and radius.max() > reach and high > joints["chest"][2]:
            names[k] = "Sash"
        elif low < pelvis[2] and radius.max() > 1.35 * arm:
            names[k] = "Skirt"
    return names
