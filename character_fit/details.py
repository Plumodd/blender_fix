"""Independent FK and face controls added to the finished Rigify armature.

The fitted MakeHuman joint pairs are in world space. Widgets and simple native
drivers live in the finished .blend and do not need an installed add-on.
"""

from math import asin, atan2, cos, hypot, pi, sin

import bpy
from mathutils import Vector


_CARPALS = ("index", "middle", "ring", "pinky")
_HEAD = "DEF-spine.006"
_FORWARD = Vector((0, -1, 0))
_UP = Vector((0, 0, 1))


def _widgets(output, rig):
    """Store wire shapes with the other Rigify widgets, outside the viewport."""
    name = "WGTS_" + rig.name
    group = output.children.get(name)
    if not group:
        group = bpy.data.collections.new(name)
        group.hide_viewport = group.hide_render = True
        output.children.link(group)
    widgets = {}

    def shape(key, *paths):
        vertices, edges = [], []
        for path in paths:
            n = len(vertices)
            vertices.extend(path)
            edges.extend((i - 1, i) for i in range(n + 1, len(vertices)))
        mesh = bpy.data.meshes.new(f"WGT-{rig.name}_CF-{key}")
        mesh.from_pydata(vertices, edges, [])
        mesh.update()
        obj = bpy.data.objects.new(mesh.name, mesh)
        group.objects.link(obj)
        widgets[key] = obj

    def ring(rx, rz, z=0, a=0, b=2*pi):
        return [(rx*cos(t), 0, z + rz*sin(t))
                for t in (a + (b-a)*i/24 for i in range(25))]

    shape("dot", ring(1, 1))
    shape("lid", ring(1, .35))
    shape("face", ring(1, 1), *[[(x + dx, y, z) for x, y, z in ring(.105, .14, .27)]
                              for dx in (-.34, .34)],
          ring(.63, .56, .05, 1.13*pi, 1.87*pi))
    shape("target", ring(1, 1), [(-.5, 0, 0), (.5, 0, 0)],
          [(0, 0, -.5), (0, 0, .5)])
    shape("gaze", ring(1, .42))
    shape("jaw", [(-1, 0, .22), (-.48, 0, -.2), (.48, 0, -.2), (1, 0, .22)])
    # Two narrow longitudinal rails joined by rounded loops are easy to pick
    # even when looking along the finger.
    shape("finger", *[[(x, y, z) for x, _, z in ring(.22, .22)] for y in (.1, .9)],
          *[[(x, .1, z), (x, .9, z)] for x, z in ((.22, 0), (-.22, 0), (0, .22), (0, -.22))])
    return widgets


def _drive(rig, bone, prop, axis, key, amount):
    # Drivers act on hidden parent bones so the animator can still key each
    # individual control on top of a blink, smile or jaw opening.
    driver = bone.driver_add(prop, axis).driver
    var = driver.variables.new()
    var.name = "value"
    var.type = 'SINGLE_PROP'
    var.targets[0].id = rig
    var.targets[0].data_path = f'pose.bones["CF-face"]["{key}"]'
    driver.type = 'SCRIPTED'
    driver.expression = f"value * {amount:.9g}"


def _blink(eye, top, bottom, points):
    """Solve upper/lower arc travel from the fitted HM08 lid margins.

    The two centre vertices blend only head and lid. Undo the quaternion
    interpolation of their fixed HM08 weights so the margins meet at blink=1.
    """
    if points is not None:
        upper, lower = (point - eye for point in points)
        gap = upper.z - lower.z
        target = lower.z + .30 * gap
        angles = []
        # Deep-set lower lids leave a fine slit from oblique views if both
        # margins merely coincide in Z. Allow a slight overlap in that case.
        overlap = max(gap * .009, min(gap * .025, (upper.length - lower.length) * .10))
        for delta, weight, height in ((upper, .922, target-overlap), (lower, .901, target)):
            radius = hypot(delta.y, delta.z)
            if gap <= 0 or delta.y >= 0 or radius <= abs(height):
                break
            angle = asin(height / radius) - atan2(delta.z, -delta.y)
            angles.append(angle + 2 * asin((1 - weight) / weight * sin(.5 * angle)))
        if len(angles) == 2:
            return max(-1.12, angles[0]), min(.70, angles[1])
    # Without known topology, estimate height/depth from the fitted lid bones.
    ratio = atan2(abs(top.z - bottom.z), abs(eye.y - (top.y + bottom.y) * .5)) / .565
    scale = max(.65, min(1.55, ratio))
    return -.418 * scale, .175 * scale


def add_details(context, rig, joints, bones, collection, coords=None):
    """Add detail controls once. Return MakeHuman weight name -> deform bone."""
    if context.mode != 'OBJECT':
        raise RuntimeError("请先切换到物体模式。")
    data = rig.data
    if "CF-face" in data.bones:
        raise ValueError("这个骨架已经有手指和表情控制。")
    if any(name not in data.bones for name in (_HEAD, "DEF-hand.L", "DEF-hand.R")):
        raise ValueError("需要带有双手和头部变形骨的 Rigify 人形骨架。")
    context.view_layer.update()
    inverse = rig.matrix_world.inverted()
    pairs = {name: (inverse @ Vector(h), inverse @ Vector(t))
             for name, (h, t) in bones.items()}
    left, right = (pairs["eye." + s][0] for s in "LR")
    center, span = left.lerp(right, .5), (left - right).length
    if span < 1e-5:
        raise ValueError("左右眼位置重合，请检查头部拟合。")

    groups = {key: data.collections.new(name) for key, name in (
        ("fingers", "CF · 手指 FK"), ("face", "CF · 表情"),
        ("gaze", "CF · 视线"), ("hidden", "CF · 内部"))}
    groups["hidden"].is_visible = False
    controls, mapping, drivers = {}, {}, []

    def new(name, start, end, parent, *, deform=False, group="hidden",
            shape=None, size=1., offset=(0., 0., 0.), roll=_UP, connected=False):
        if (end - start).length < 1e-6:
            raise ValueError(f"{name} 关节距离过小，请检查拟合。")
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = start, end
        bone.parent = data.edit_bones[parent]
        bone.use_connect = connected
        bone.use_deform = deform
        bone.align_roll(roll)
        # Explicit membership avoids inheriting the active Rigify collection.
        for old in list(bone.collections):
            old.unassign(bone)
        groups[group].assign(bone)
        if shape:
            controls[name] = (group, shape, size, offset)
        return name

    def expression(src, label, position, radius, smile=None, parent=_HEAD):
        # Local XYZ corresponds to (-X, -Y, +Z) in the armature.
        pair = (position, position + _FORWARD * radius)
        if smile:
            parent = new("MCH-CF-" + label, *pair, parent)
            for axis, value in enumerate(smile):
                if value:
                    drivers.append((parent, "location", axis, "smile", value * span))
        mapping[src] = new("CF-" + label, *pair, parent, deform=True,
                           group="face", shape="dot", size=radius,
                           offset=(0, .15 * span, 0))

    def hand(side, sign):
        wrist = "DEF-hand" + side
        index, middle, pinky = (pairs[f"finger{i}-1" + side][0] for i in (2, 3, 5))
        across = index - pinky
        palm = (pairs["finger3-1" + side][1] - middle).cross(across) * sign
        for i, digit in enumerate(("thumb", *_CARPALS), 1):
            parent = wrist
            axis = pinky - pairs["finger1-2" + side][0] if i == 1 else palm
            if i > 1:
                src = f"metacarpal{i-1}" + side
                mapping[src] = parent = new(
                    "CF-palm." + digit + side, *pairs[src], wrist, roll=axis,
                    deform=True, group="fingers", shape="finger", size=.66)
            for j in (1, 2, 3):
                src = f"finger{i}-{j}" + side
                mapping[src] = parent = new(
                    f"CF-{digit}.{j:02}" + side, *pairs[src], parent, roll=axis,
                    connected=j > 1, deform=True, group="fingers", shape="finger")

    def face():
        badge = center + Vector((1.66, -.42, .24)) * span
        new("CF-face", badge, badge + _FORWARD * span * .25, _HEAD,
            group="face", shape="face", size=span * .23)
        gaze = center + _FORWARD * span * 3.4
        new("CF-gaze", gaze, gaze + _FORWARD * span * .25, _HEAD,
            group="gaze", shape="gaze", size=span * .86)
        jaw = pairs["jaw"]
        base = new("MCH-CF-jaw", *jaw, _HEAD)
        drivers.append((base, "rotation_euler", 0, "jaw_open", -.37))
        mapping["jaw"] = new("CF-jaw", *jaw, base, deform=True,
                             group="face", shape="jaw", size=span * .42,
                             offset=(0, (jaw[1] - jaw[0]).length * 1.24, .13 * span))
        mapping["special04"] = "CF-jaw"
        for name in pairs:
            if name.startswith("tongue"):
                mapping[name] = "CF-jaw"
        expression("oris05", "lip.upper", pairs["oris05"][1], .057 * span)
        expression("oris01", "lip.lower", pairs["oris01"][1], .057 * span, parent="CF-jaw")
        for side, sign in ((".L", 1), (".R", -1)):
            eye = pairs["eye" + side][0]
            target = gaze + eye - center
            new("CF-gaze" + side, target, target + _FORWARD * span * .16, "CF-gaze",
                group="gaze", shape="target", size=span * .14)
            mapping["eye" + side] = new("DEF-CF-eye" + side, eye, eye + _FORWARD * span * .4,
                                         _HEAD, deform=True)
            mapping["special05" + side] = _HEAD
            top, bottom = (pairs[f"orbicularis0{i}" + side][1] for i in (3, 4))
            indices = (6785, 6828) if side == ".L" else (1, 44)
            points = [inverse @ Vector(coords[i]) for i in indices] if coords is not None else None
            up, down = _blink(eye, top, bottom, points)
            for idx, lid, angle, z in ((3, "upper", up, .096), (4, "lower", down, -.096)):
                name = "CF-lid." + lid + side
                pair = (eye, eye + _FORWARD * span * .33)
                base = new("MCH-" + name, *pair, _HEAD)
                drivers.append((base, "rotation_euler", 0, "blink" + side, angle))
                if points and idx == 3:
                    # Relieve compression at the outer corner of wide eyes.
                    # Mirror the axial tilt and keep it below ten degrees.
                    turn = sign * min(.17, max(0., abs(up - down) - .49) * .36)
                    drivers.append((base, "rotation_euler", 1, "blink" + side, turn))
                mapping[f"orbicularis0{idx}" + side] = new(
                    name, *pair, base, deform=True, group="face", shape="lid",
                    size=span * .136, offset=(0, .36 * span, z * span))
            for key, label, radius, smile, parent in (
                ("oculi01", "brow", .082, None, _HEAD),
                ("risorius03", "cheek", .075, (-.025*sign, 0, .065), _HEAD),
                ("levator06", "nose", .045, None, _HEAD),
                ("levator05", "corner", .062, (-.085*sign, -.018, .137), _HEAD),
                ("oris03", "lip.upper", .047, (-.042*sign, 0, .045), _HEAD),
                ("oris07", "lip.lower", .047, (-.05*sign, 0, .087), "CF-jaw"),
            ):
                src = key + side
                a, b = pairs[src]
                expression(src, label + side, a.lerp(b, .5), span * radius, smile, parent)

    # Only the target armature may enter edit mode (multi-object edit would
    # unnecessarily touch other open rigs).
    for obj in context.selected_objects:
        obj.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        hand(".L", 1)
        hand(".R", -1)
        face()
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')

    shapes = _widgets(collection, rig)
    pose = rig.pose.bones
    for name, (group, kind, size, offset) in controls.items():
        pb = pose[name]
        pb.rotation_mode = 'XYZ'
        pb.custom_shape = shapes[kind]
        pb.use_custom_shape_bone_size = group == "fingers"
        pb.custom_shape_scale_xyz = (size,) * 3
        pb.custom_shape_translation = offset
        pb.lock_scale = (True,) * 3
        pb.lock_location = (group == "fingers" or name == "CF-face",) * 3
        pb.lock_rotation = (group == "gaze" or name == "CF-face",) * 3
        pb.bone.color.palette = ('THEME04' if name.endswith(".L") else
                                 'THEME01' if name.endswith(".R") else 'THEME03')
    face_control = pose["CF-face"]
    for key, label in (("blink.L", "左眼闭合"), ("blink.R", "右眼闭合"),
                       ("smile", "微笑"), ("jaw_open", "张嘴")):
        face_control[key] = 0.
        face_control.id_properties_ui(key).update(
            min=0., max=1., default=0., description=label)
    for name, prop, axis, key, amount in drivers:
        pose[name].rotation_mode = 'XYZ'
        _drive(rig, pose[name], prop, axis, key, amount)
    for side in (".L", ".R"):
        track = pose["DEF-CF-eye" + side].constraints.new('DAMPED_TRACK')
        track.target, track.subtarget = rig, "CF-gaze" + side
        track.track_axis = 'TRACK_Y'
    rig.update_tag()
    context.view_layer.update()
    return mapping
