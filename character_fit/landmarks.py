"""Fit a standing A/T-pose from Blender world vertices, without a mesh template.

Coordinates are Z up, the subject faces -Y, and the subject's left is +X.
All distance thresholds below are fractions of the observed height. The input
must describe the body, without a ground plane, weapons or detached props.
"""

import numpy as np


def _band(points, values, target, radius, count=10):
    """A slice, expanded to the nearest vertices on sparse polygon rings."""
    delta = np.abs(values - target)
    mask = delta <= radius
    if mask.sum() >= count:
        return points[mask]
    count = min(count, len(points))
    if count == 0:
        raise ValueError("缺少身体截面，请检查躯干、四肢和模型朝向。")
    return points[np.argpartition(delta, count - 1)[:count]]


def _bounds(points):
    # Surface midranges are much less sensitive to locally dense detail than
    # centroids (e.g. eyes, fingertips and the front of a knee).
    if len(points) >= 100:
        return np.percentile(points, [1, 99], axis=0)
    return points.min(axis=0), points.max(axis=0)


def _width(points, z):
    # Separate a hanging arm from the trunk by the first lateral gap. Folding
    # the two sides together keeps sparse or asymmetric loop samples useful.
    x = np.sort(np.abs(_band(points, points[:, 2], z, .011, 24)[:, 0]))
    gap_size = max(.02, .138 / np.sqrt(len(x)))
    gaps = np.flatnonzero((x[:-1] > .027) & (np.diff(x) > gap_size))
    return x[gaps[0]] if len(gaps) else x[-1]


def _trunk(points):
    x, _, z = points.T
    # First midline vertices above the leg gap locate the crotch. If touching
    # legs obscure it, use the pelvis prior, then refine from thigh samples.
    mid = z[(np.abs(x) < .004) & (z > .27) & (z < .63)]
    crotch = mid.min() if len(mid) and .315 < mid.min() < .59 else .46
    levels = np.linspace(crotch + .095, .93, 48)
    widths = np.array([_width(points, level) for level in levels])
    waist = np.percentile(widths[:18], 25)
    if not .025 < waist < .21:
        raise ValueError("无法定位躯干，请选取直立、Z 轴朝上的完整人物。")
    # Shoulder top is the first strong narrowing into the neck. This also
    # works when a large stylized head widens again above that narrowing.
    sustained = np.maximum.reduce((widths[:-2], widths[1:-1], widths[2:]))
    narrow = np.flatnonzero((levels[:-2] > crotch + .205) & (sustained < .76 * waist))
    if len(narrow):
        upper = levels[narrow[0]]
    else:
        upper = levels[20 + np.argmin(sustained[20:])]
    # Use the upper rib cage, not the pelvis or lower waist, as the estimate
    # of shoulder spread. A/T arm silhouettes merge into the trunk at the pit.
    trunk = widths[(levels > crotch + .42 * (upper - crotch))
                   & (levels < upper - .055) & (widths <= 1.46 * waist)]
    radius = np.percentile(trunk, 95) if len(trunk) else waist
    strip = z[(np.abs(x) > .8 * radius) & (np.abs(x) < 1.5 * radius)
              & (z > upper - .13) & (z < upper + .006)]
    if not len(strip):
        raise ValueError("找不到肩部轮廓，请检查模型朝向和站姿。")
    ridge = strip.max()
    neck = min(ridge + .01, .92)
    hip = crotch + np.clip(.6 * radius, .041, .069)
    if neck - hip < .16:
        raise ValueError("肩胯距离异常，请使用完整的直立 A 或 T 姿势人形。")
    core = points[np.abs(x) <= radius]

    def center(height, back):
        a, b = _bounds(_band(core, core[:, 2], height, .014))
        return np.array([0., a[1] + back * (b[1] - a[1]), height])

    out = {
        "pelvis": center(hip + .014, .51),
        "chest": center(.30 * hip + .70 * neck, .69),
        "neck": center(ridge - .003, .57),  # exclude a low chin
        "head": center(neck + .41 * (1. - neck), .74),
        "top": center(.985, .53),
    }
    out["neck"][2] = neck
    out["top"][2] = 1.
    return out, radius, ridge, hip, crotch


def _arm(side, radius, ridge, neck_y):
    x, _, z = side.T
    root_x = 1.14 * radius
    cap = side[(np.abs(x - root_x) < .18 * radius) & (z >= ridge - .075)
               & (z <= ridge + .005)]
    if len(cap) >= 5:
        a, b = _bounds(cap)
        root_y = (a[1] + b[1]) * .5
        thickness = np.clip(.40 * (b[1] - a[1]), .017, .055)
    else:
        root_y, thickness = neck_y, .32 * radius
    shoulder = np.array([root_x, root_y, ridge - thickness])

    # 3-D spherical slices follow bent arms even when the forearm points
    # forward and the fingers have nearly the same X as the wrist.
    distance = np.linalg.norm(side - shoulder, axis=1)
    ok = ((x > root_x + .20 * distance) & (z > shoulder[2] - .47)
          & (z < ridge + .12))
    arm, distance = side[ok], distance[ok]
    if len(arm) < 12 or not .14 < distance.max() < .80:
        raise ValueError("手臂轮廓不完整，请让双臂向两侧张开，采用 A 或 T 姿势。")
    reach = distance.max()

    def joint(fraction):
        section = _band(arm, distance, reach * fraction, .032 * reach, 8)
        if np.min(np.abs(np.linalg.norm(section - shoulder, axis=1)
                         - reach * fraction)) > .135 * reach:
            raise ValueError("手臂截面中断，请去掉道具，并检查肘部到手腕是否完整。")
        a, b = _bounds(section)
        return .5 * (a + b)

    # Bias the elbow towards the upper arm axis, and the wrist towards the
    # forearm axis, to reduce the effects of elbow folds and an extended thumb.
    elbow = .60 * joint(.395) + .40 * (shoulder + 1.36 * (joint(.29) - shoulder))
    wrist = .65 * joint(.71) + .35 * (1.50 * joint(.65) - .50 * joint(.53))
    return dict(shoulder=shoulder, elbow=elbow, wrist=wrist, hand=joint(.855))


def _leg(side, hip_z, crotch, pelvis_y, radius):
    x, _, z = side.T
    foot = side[z < .065]
    if len(foot) < 6 or foot[:, 2].min() > .03:
        raise ValueError("未定位到双脚，请检查模型是否完整、双脚是否落地。")
    front, back = foot[:, 1].min(), foot[:, 1].max()
    depth = back - front
    if depth < .015:
        raise ValueError("脚部厚度异常，请确认人物面朝 -Y、Z 轴朝上。")
    ankle_z = np.clip(.30 * depth, .035, .065)
    a, b = _bounds(_band(side, z, ankle_z + .014, .012))
    ankle = np.array([.5 * (a[0] + b[0]), .38 * a[1] + .62 * b[1], ankle_z])
    knee_z = ankle_z + .475 * (hip_z - ankle_z)
    a, b = _bounds(_band(side, z, knee_z, .014))
    knee = np.array([.5 * (a[0] + b[0]), .57 * a[1] + .43 * b[1], knee_z])
    # A low A pose can put fingertips at the height of the thigh.
    thigh = side[x < max(1.72 * radius, 1.5 * knee[0])]
    a, b = _bounds(_band(thigh, thigh[:, 2], crotch - .021, .014))
    hip = np.array([.5 * (a[0] + b[0]), pelvis_y, hip_z])

    def sole(t, floor=False):
        station = front + t * depth
        a, b = _bounds(_band(foot, foot[:, 1], station, .075 * depth, 5))
        return np.array([.5 * (a[0] + b[0]), station,
                         0. if floor else .5 * (a[2] + b[2])])

    return dict(hip=hip, knee=knee, ankle=ankle, ball=sole(.23),
                toe=sole(.02), heel=sole(.96, True))


def detect(points):
    """Return 25 world-space landmarks as NumPy vectors; raise ValueError on
    obviously unsuitable inputs. Joint centers are estimates, not anatomy data.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 80 or not np.isfinite(p).all():
        raise ValueError("需要至少 80 个有效的三维顶点，请选择完整人物网格。")
    lo, hi = p.min(axis=0), p.max(axis=0)
    width, depth, height = hi - lo
    if (height <= 0. or not .32 * height < width < 1.75 * height
            or not .035 * height < depth < .80 * height):
        raise ValueError("外形比例异常，请检查人物为 Z 轴朝上、面朝 -Y 的 A 或 T 姿势。")
    if len(p) > 80000:
        p = p[np.linspace(0, len(p) - 1, 80000, dtype=int)]
    origin = lo.copy()
    p = (p - origin) / height
    # Estimate the midline independently of arm length and pose asymmetry.
    centers = []
    for level in (.12, .25, .34, .94, .97):
        sl = _band(p, p[:, 2], level, .023)
        a, b = _bounds(sl)
        centers.append(.5 * (a[0] + b[0]))
    mid = np.median(centers)
    p[:, 0] -= mid
    origin[0] += mid * height
    shins = p[(p[:, 2] > .10) & (p[:, 2] < .28)]
    if (len(shins) < 8 or np.mean(np.abs(shins[:, 0]) < .008) > .10
            or np.ptp(shins[:, 0]) > .75 * width / height):
        raise ValueError("无法区分两条腿，请分开双腿并选取完整人物。")
    out, radius, ridge, hip, crotch = _trunk(p)
    for suffix, sign in ((".L", 1.), (".R", -1.)):
        reflect = np.array([sign, 1., 1.])
        side = p[p[:, 0] * sign > 0] * reflect
        joints = _arm(side, radius, ridge, out["neck"][1])
        joints.update(_leg(side, hip, crotch, out["pelvis"][1], radius))
        out.update({name + suffix: pos * reflect for name, pos in joints.items()})
    return {name: pos * height + origin for name, pos in out.items()}
