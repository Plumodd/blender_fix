"""Build a character in a new collection, with reversible source visibility."""
from contextlib import contextmanager
from math import cos, pi, sin
from time import perf_counter
import uuid

import bpy
import numpy as np
from mathutils import Vector

from . import bend, costume, fitting, knee, skin, wardrobe
from .details import add_details
from .landmarks import detect
from .rig import generate


LABELS = {
    "pelvis": "骨盆", "chest": "胸", "neck": "颈根", "head": "两耳中点", "top": "头顶",
    "shoulder": "肩", "elbow": "肘", "wrist": "腕", "hand": "掌指",
    "hip": "髋", "knee": "膝", "ankle": "踝", "ball": "前脚掌", "toe": "脚尖", "heel": "脚跟",
}
KEYS = tuple(list(LABELS)[:5] + [k + s for s in (".L", ".R") for k in list(LABELS)[5:]])


def _new_group(context, name):
    group = bpy.data.collections.new(name)
    context.scene.collection.children.link(group)
    return group


@contextmanager
def transaction(context):
    """Roll back only IDs created by this synchronous build on failure."""
    stores = ("objects", "collections", "armatures", "meshes", "materials", "texts")
    previous = {k: {x.as_pointer() for x in getattr(bpy.data, k)} for k in stores}
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    watched = set(selected)
    if active:
        watched.add(active)
    guides = context.scene.cf_settings.guides
    if guides:
        for k in guides.keys():
            if k == "cf_source" or k.startswith("cf_part_"):
                obj = guides.get(k)
                if obj and obj.name in context.view_layer.objects:
                    watched.add(obj)
    visibility = {o: (o.hide_get(), o.hide_render) for o in watched}
    try:
        yield
    except Exception:
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for name in stores:
            store = getattr(bpy.data, name)
            for item in list(store):
                if item.as_pointer() not in previous[name]:
                    store.remove(item, do_unlink=True)
        context.view_layer.update()
        for obj, (hidden, render) in visibility.items():
            obj.hide_set(hidden)
            if obj.hide_render != render:
                obj.hide_render = render
            obj.select_set(obj in selected)
        context.view_layer.objects.active = active
        raise


def _points(obj):
    points = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", points)
    matrix = np.array(obj.matrix_world)
    return points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _source(context, obj):
    if not obj or obj.type != 'MESH' or obj.name not in context.view_layer.objects:
        raise ValueError("请在物体模式最后选中完整身体网格。")
    if obj.get("cf_result"):
        raise ValueError("当前选中的是生成结果，请显示并选择原始身体。")
    if any(m.type == 'ARMATURE' and m.object and m.show_viewport
           and m.object.data.pose_position == 'POSE' for m in obj.modifiers):
        raise ValueError("已有骨架，请先将原骨架设为静置位置，或禁用原骨架修改器。")
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    if not len(evaluated.data.polygons):
        raise ValueError("所选网格没有面。")
    points = _points(evaluated)
    if len(points) < 80 or not np.isfinite(points).all() or np.ptp(points[:, 2]) < 1e-4:
        raise ValueError("需要完整人形，至少 80 个有效顶点，并且 Z 轴朝上。")
    return points, evaluated


def _default_guides(points):
    base = fitting.load_template()["coords"]
    center = (points.min(axis=0) + points.max(axis=0)) * .5
    pivot = (base.min(axis=0) + base.max(axis=0)) * .5
    scale = np.ptp(points[:, 2]) / np.ptp(base[:, 2])
    return {key: center + (pos - pivot) * scale for key, pos in detect(base).items()}


def _others(context, source):
    if not context.scene.cf_settings.include_selected:
        return []
    return [o for o in context.selected_objects if o != source and o.type == 'MESH'
            and not o.get("cf_result")]


def _landmarks(obj, points):
    error = None
    if costume.supported(obj):
        try:
            return costume.landmarks(obj, points), "LABELS"
        except ValueError as material_error:
            error = material_error
    if costume.layered(obj):
        try:
            return costume.landmarks(obj, points, anonymous=True), "GROUPS"
        except ValueError as inference_error:
            # Large layered meshes can give plausible but erroneous body
            # slices through hair and fabric. Ask for guides in that case.
            if len(obj.material_slots) >= 8 and obj.data.shape_keys:
                raise ValueError(f"{error or inference_error} 请用定位点校准。") from None
    return detect(points), "SURFACE"


def mark(context):
    settings = context.scene.cf_settings
    source = context.active_object
    points, evaluated = _source(context, source)
    warning = ""
    try:
        joints, method = _landmarks(evaluated, points)
    except ValueError as error:
        joints = _default_guides(points)
        method = "LABELS" if costume.supported(source) else "SURFACE"
        warning = str(error) + " 已放置参考点，请手调。"
    group = _new_group(context, "CF · 关节校准")
    group["cf_source"] = source
    group["cf_method"] = method
    group["cf_session"] = uuid.uuid4().hex
    for i, obj in enumerate(_others(context, source)):
        group["cf_part_" + str(i)] = obj
    for key, pt in joints.items():
        part, _, side = key.partition(".")
        name = "CF · " + LABELS[part] + ("." + side if side else "")
        point = bpy.data.objects.new(name, None)
        group.objects.link(point)
        point.location = pt
        point.empty_display_type = 'SPHERE'
        point.empty_display_size = np.ptp(points[:, 2]) * (.006 if part in ("heel", "toe", "ball") else .01)
        point.show_in_front = True
        point.hide_render = True
        point["cf_key"], point["cf_session"] = key, group["cf_session"]
    settings.guides = group
    for obj in context.selected_objects:
        obj.select_set(False)
    context.view_layer.update()
    return warning


def clear_guides(settings):
    group = settings.guides
    if not group or not group.get("cf_session"):
        return
    settings.guides = None
    for obj in list(group.objects):
        if obj.type == 'EMPTY' and obj.get("cf_session") == group["cf_session"]:
            bpy.data.objects.remove(obj, do_unlink=True)
    if not group.objects and not group.children:
        bpy.data.collections.remove(group)


def _inputs(context, manual):
    if not manual:
        source = context.active_object
        points, evaluated = _source(context, source)
        return source, _others(context, source), points, evaluated, *_landmarks(evaluated, points)
    group = context.scene.cf_settings.guides
    if not group or not group.get("cf_session"):
        raise ValueError("请先生成定位点。")
    source = group.get("cf_source")
    points, evaluated = _source(context, source)
    markers = [o for o in group.objects if o.get("cf_session") == group["cf_session"]]
    joints = {o.get("cf_key"): np.array(o.matrix_world.translation) for o in markers}
    if set(joints) != set(KEYS) or len(markers) != len(KEYS):
        raise ValueError("定位点缺失或重复，请清除后重新识别。")
    parts = [group[k] for k in group.keys() if k.startswith("cf_part_") and group[k]]
    return source, parts, points, evaluated, joints, group.get("cf_method", "SURFACE")


def _material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    return mat


def _mesh(group, name, coords, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    obj["cf_result"] = True
    return obj


def _body(group, coords, template):
    obj = _mesh(group, "CF · 动画拓扑", coords.tolist(), template["faces"].tolist())
    uv = obj.data.uv_layers.new(name="HM08")
    uv.data.foreach_set("uv", template["uv"].ravel())
    obj.data.materials.append(_material("CF · Clay", (.48, .59, .68)))
    return obj


def _eyes(group, rig, bones, coords):
    """Spheres with an iris along -Y. Match radius to the two fitted lid centres."""
    mats = [_material("CF · Sclera", (.82, .86, .88)), _material("CF · Iris", (.035, .20, .23)),
            _material("CF · Pupil", (.006, .013, .02))]
    for suffix, indices in ((".L", [6785, 6828]), (".R", [1, 44])):
        center = np.array(bones["eye" + suffix][0])
        radius = .955 * np.min(np.linalg.norm(coords[indices] - center, axis=1))
        vertices, faces, colors = [[0., -1., 0.]], [], []
        count = 40
        for i in range(1, 32):
            a = pi * i / 32
            for k in range(count):
                t = k * 2 * pi / count
                vertices.append((sin(a) * cos(t), -cos(a), sin(a) * sin(t)))
        vertices.append((0., 1., 0.))
        for i in range(32):
            for k in range(count):
                a, b = (i - 1) * count + 1 + k, (i - 1) * count + 1 + (k + 1) % count
                if i == 0:
                    faces.append((0, a + count, b + count))
                elif i == 31:
                    faces.append((a, len(vertices) - 1, b))
                else:
                    faces.append((a, a + count, b + count, b))
                colors.append(2 if i < 3 else 1 if i < 6 else 0)
        eye = _mesh(group, "CF · Eye" + suffix, (np.array(vertices) * radius + center).tolist(), faces)
        for mat in mats:
            eye.data.materials.append(mat)
        eye.data.polygons.foreach_set("material_index", np.array(colors, dtype=np.int32))
        skin.bind(eye, rig, [{"DEF-CF-eye" + suffix: 1.0}] * len(vertices))


def _copy(context, group, source, coords, faces, rows, rig, is_body=False,
          profile=None, join=False, stationary=None):
    dup = wardrobe.local_copy(group, source, "CF · 身体 · " if is_body else "CF · ")
    wardrobe.clear_marks(dup.data)
    context.view_layer.update()
    points = _points(dup)
    if not is_body and any(k in source.name.lower() for k in ("eyeball", "眼球", "eye.", "eyes")):
        middlex = (rig.matrix_world @ rig.data.bones["DEF-spine.006"].head_local).x
        projected = [{"DEF-CF-eye.L" if x > middlex else "DEF-CF-eye.R": 1.}
                     for x in points[:, 0]]
    else:
        projected = skin.transfer(coords, faces, rows, points)
    if profile:
        if stationary is not None:
            detached = wardrobe.body_priority(dup.data, stationary, profile)
        projected = profile.apply(dup, points, projected, rig)
        if stationary is not None:
            knee.preserve_clearance(dup, rig, points, projected, profile, detached)
    mapping = None
    if stationary is not None:
        mapping, points, projected = wardrobe.keep_animated(dup, stationary, points, projected, profile)
    if profile:
        if join:
            if context.scene.cf_settings.knee_rings:
                from . import knee_rebuild
                points, projected = knee_rebuild.rebuild(dup, points, projected, profile, rig)
            rig["cf_joined"] = costume.quadrangulate(dup, points, profile)
            if stationary is None:
                dup.name = "CF · 服装布线 · " + source.name
        knee.correct(dup, rig, points, projected, profile)
    wardrobe.remap_body(dup, rig, mapping)
    skin.bind(dup, rig, projected)
    return dup


def set_result_visible(rig, visible):
    for k in list(rig.keys()):
        if not k.startswith("cf_src_"):
            continue
        source = rig.get(k)
        if not source or source.name not in bpy.context.view_layer.objects:
            continue
        source.hide_set(True if visible else bool(rig.get("hidden_" + k, False)))
        source.hide_render = True if visible else bool(rig.get("render_" + k, False))
    rig.hide_set(not visible)
    rig["cf_visible"] = visible
    wardrobe.view(rig, bpy.context.view_layer, rendering=True)


def build(context, manual=False):
    start = perf_counter()
    settings = context.scene.cf_settings
    context.view_layer.update()
    source, parts, points, evaluated, joints, method = _inputs(context, manual)
    dressed = method in ("LABELS", "GROUPS")
    join = settings.mode == 'AUTO' and dressed
    template_mode = settings.mode == 'RETOPO' or (settings.mode == 'AUTO'
                     and not dressed and not costume.prefer_copy(source)
                     and not (settings.static_clothes and wardrobe.marked(source)))
    if any(o.library for o in [source] + parts):
        raise ValueError("请将外部链接网格转为本地副本后再试。")
    if any(m.type == 'MIRROR' and m.show_viewport
           for o in (parts if template_mode else [source] + parts) for m in o.modifiers):
        raise ValueError("保留原网格或绑定分件时，请在输入副本上先应用镜像。")
    template = fitting.load_template()
    faces = [poly.vertices[:] for poly in evaluated.data.polygons]
    coords, bones, errors = fitting.fit(template, points, faces, joints, settings.iterations)
    crossings = len(fitting.intersections(coords, template["faces"]))
    profile = None
    if dressed and not template_mode:
        profile = costume.Profile.prepare(source, _points(source),
                    [poly.vertices[:] for poly in source.data.polygons], joints, bones,
                    anonymous=method == "GROUPS")
    stationary = None
    if settings.static_clothes:
        stationary = wardrobe.classify(source, _points(source), joints, profile)
    vectors = {k: Vector(v) for k, v in joints.items()}
    group = _new_group(context, "CF · " + source.name)
    rig, meta = generate(context, vectors, group, fitted_legs=dressed)
    for group_bones in rig.data.collections_all:
        if group_bones.name.endswith("(Tweak)"):
            group_bones.is_visible = False
    extra = add_details(context, rig, vectors, bones, group,
                        coords=coords if template_mode else None)
    rows = bend.adjust(coords, skin.weights(template, coords, rig, extra), rig)
    cloth_group = None
    if stationary is not None or (settings.static_clothes and parts):
        cloth_group = bpy.data.collections.new("CF · 静态服装")
        group.children.link(cloth_group)
    if stationary is not None:
        wardrobe.detach(cloth_group, rig, source, stationary)
    if template_mode:
        body = _body(group, coords, template)
        skin.bind(body, rig, rows)
        if settings.eyes:
            _eyes(group, rig, bones, coords)
    else:
        body = _copy(context, group, source, coords, template["faces"], rows, rig, True,
                     profile=profile, join=join, stationary=stationary)
        if stationary is not None:
            # A dressed game mesh often has no continuous surface underneath.
            # Keep an independent full mannequin for checking the motion.
            proxy = _body(group, coords, template)
            proxy.name = "CF · 动作替身 · " + source.name
            proxy["cf_proxy"] = True
            proxy.hide_render = True
            skin.bind(proxy, rig, rows)
            rig["cf_pose_proxy"] = proxy
    for part in parts:
        if settings.static_clothes:
            wardrobe.detach(cloth_group, rig, part)
        else:
            _copy(context, group, part, coords, template["faces"], rows, rig)
    context.view_layer.update()
    from . import bl_info
    rig["cf_version"] = ".".join(str(v) for v in bl_info["version"])
    rig["cf_static_clothes"] = bool(settings.static_clothes)
    rig["cf_method"] = method
    rig["cf_manual"] = manual
    rig["cf_body"] = body
    rig["cf_p95"] = float(errors[1])
    rig["cf_intersections"] = crossings
    rig["cf_mode"] = "COSTUME" if join else ("RETOPO" if template_mode else "KEEP")
    for i, obj in enumerate([source] + parts):
        key = "cf_src_" + str(i)
        rig[key] = obj
        rig["hidden_" + key], rig["render_" + key] = obj.hide_get(), obj.hide_render
        obj.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    set_result_visible(rig, True)
    settings.last_rig = rig
    elapsed = perf_counter() - start
    status = f"{len(body.data.polygons):,} 面 · {elapsed:.1f} 秒 · 拟合 P95 为身高 {errors[1]:.2%}"
    if rig.get("cf_cloth_count"):
        status += f" · 服装独立静置 {rig['cf_cloth_faces']:,} 面"
    elif settings.static_clothes and dressed:
        status += " · 未分出服装，请在原件上选面标记"
    if crossings:
        status += f" · 模板有 {crossings} 对相交面"
    if method == "GROUPS":
        status += " · 已按材质分组推断部件，请检查服饰"
    if settings.mode == 'AUTO' and not dressed and not template_mode and stationary is None:
        status += " · 未识别分层，已保留网格"
    if manual:
        clear_guides(settings)
    return status, bool(crossings or errors[1] > .01 or
                        (settings.static_clothes and dressed and not rig.get("cf_cloth_count")))
