"""Fit Blender's bundled Rigify basic human to world-space landmarks."""

from contextlib import contextmanager
from math import isfinite

import addon_utils
import bpy
from mathutils import Vector


@contextmanager
def _rigify():
    # 4.5 reads preferences.addons["rigify"] during register(), so a plain
    # enable(default_set=False) fails on factory settings. Restore on exit.
    prefs = bpy.context.preferences
    was_enabled = addon_utils.check("rigify")[1]
    temporary = "rigify" not in prefs.addons
    dirty = prefs.is_dirty
    try:
        if not was_enabled and not addon_utils.enable("rigify", default_set=temporary):
            raise RuntimeError("无法启用内置 Rigify，请检查 Blender 安装。")
        yield
    finally:
        if not was_enabled:
            if addon_utils.check("rigify")[1]:
                addon_utils.disable("rigify", default_set=temporary)
            prefs.is_dirty = dirty


def _bend(start, joint, end, sign, minimum=.018):
    """Leave a straight limb a small bend so its IK plane is well-defined."""
    axis = end - start
    normal = Vector((0, sign, 0))
    if not axis.length or abs(axis.normalized().y) > 0.99:
        raise ValueError("无法确定肘或膝的弯曲方向，请检查四肢标记。")
    normal = (normal - normal.project(axis)).normalized()
    offset = (joint - start).dot(normal)
    return joint + normal * max(0, minimum * axis.length - offset)


def _layout(points, fitted_legs=False):
    """Return head/tail pairs in armature space and the ground-level origin."""
    p = {key: Vector(value) for key, value in points.items()}
    if any(len(v) != 3 or not all(map(isfinite, v)) for v in p.values()):
        raise ValueError("关节坐标无效。")
    origin = p["pelvis"].copy()
    origin.z = min(p["heel.L"].z, p["heel.R"].z)
    for point in p.values():
        point -= origin
    pelvis, chest, neck, head, top = (p[k] for k in ("pelvis", "chest", "neck", "head", "top"))
    spine = [pelvis, pelvis.lerp(chest, .33), pelvis.lerp(chest, .65),
             chest, neck, neck.lerp(head, .5), head, top]
    bones = {("spine" if not i else f"spine.{i:03}"): (a, b)
             for i, (a, b) in enumerate(zip(spine, spine[1:]))}
    for side, sign in ((".L", 1), (".R", -1)):
        shoulder, elbow, wrist, hand, hip, knee, ankle, ball, toe, heel = (
            p[name + side] for name in ("shoulder", "elbow", "wrist", "hand", "hip",
                                        "knee", "ankle", "ball", "toe", "heel"))
        elbow = _bend(shoulder, elbow, wrist, 1)
        knee = _bend(hip, knee, ankle, -1, .010 if fitted_legs else .018)
        width = abs(shoulder.x - neck.x)
        clavicle = Vector((neck.x + sign * .12 * width, neck.y - .24 * width, shoulder.z))
        breast = chest + Vector((sign * width * .53, 0, 0))
        iliac = Vector((hip.x, pelvis.y - .2 * width, spine[1].z))
        half_heel = (heel - toe).cross(Vector((0, 0, 1))) * (.19 * sign)
        bones.update({
            "pelvis" + side: (pelvis, iliac),
            "breast" + side: (breast + Vector((0, .22 * width, 0)),
                               breast - Vector((0, .43 * width, 0))),
            "shoulder" + side: (clavicle, shoulder),
            "upper_arm" + side: (shoulder, elbow),
            "forearm" + side: (elbow, wrist),
            "hand" + side: (wrist, hand),
            "thigh" + side: (hip, knee),
            "shin" + side: (knee, ankle),
            "foot" + side: (ankle, ball),
            "toe" + side: (ball, toe),
            "heel.02" + side: (heel - half_heel, heel + half_heel),
        })
    for name, (a, b) in bones.items():
        if (a - b).length < 1e-5 or (name.startswith("foot.") and (a - b).xy.length < 1e-5):
            raise ValueError(f"{name} 骨骼过短，请检查标记或模型比例。")
    return bones, origin


def _rig_name():
    # Rigify searches the whole scene for widget objects by name, even when
    # given a fresh widget collection. Never borrow an existing rig's widgets.
    names = set(bpy.data.objects.keys())
    index = 0
    while True:
        name = "CF_Rig" if not index else f"CF_Rig.{index:03}"
        if name not in names and not any(n.startswith(f"WGT-{name}_") for n in names):
            return name
        index += 1


def _clear_duplicate_data(data, widgets):
    # Rigify duplicates the metarig, joins it and leaves the temporary armature
    # behind. The widget pointer is unique to this generation, unlike its name.
    for arm in list(bpy.data.armatures):
        if arm != data and arm.get("rigify_widgets_collection") == widgets:
            if arm.users:
                for obj in list(bpy.data.objects):
                    if obj.data == arm:
                        bpy.data.objects.remove(obj, do_unlink=True)
            if not arm.users:
                bpy.data.armatures.remove(arm)


def generate(context, joints, collection, fitted_legs=False):
    """Return (control rig, hidden editable metarig) in Object mode."""
    if context.mode != 'OBJECT':
        raise RuntimeError("请先切换到物体模式。")
    bones, origin = _layout(joints, fitted_legs)
    layer = context.view_layer
    layer.update()
    previous_layer = layer.active_layer_collection
    active = layer.objects.active
    selected = list(context.selected_objects)
    with _rigify():
        from rigify.generate import generate_rig
        from rigify.metarigs.Basic import basic_human
        from rigify.utils.collections import list_layer_collections

        output = next((lc for lc in list_layer_collections(layer.layer_collection, selectable=True)
                       if lc.collection == collection), None)
        if output is None:
            raise RuntimeError("请将输出集合设为可见、可选。")
        name = _rig_name()
        data = bpy.data.armatures.new("CF_Metarig")
        meta = bpy.data.objects.new(data.name, data)
        widgets = bpy.data.collections.new("WGTS_" + name)
        try:
            collection.objects.link(meta)
            widgets.hide_viewport = widgets.hide_render = True
            collection.children.link(widgets)
            data.rigify_widgets_collection = widgets
            data.rigify_rig_basename = name
            layer.active_layer_collection = output
            for obj in selected:
                obj.select_set(False)
            meta.select_set(True)
            layer.objects.active = meta
            mapping = basic_human.create(meta)
            for key, (start, end) in bones.items():
                bone = data.edit_bones[mapping[key]]
                bone.head, bone.tail = start, end
                bone.bbone_x = bone.bbone_z = bone.length * .05
            bpy.ops.object.mode_set(mode='OBJECT')
            generate_rig(context, meta)
            _clear_duplicate_data(data, widgets)
            rig = data.rigify_target_rig
            rig.location = meta.location = origin
            rig.show_in_front = True
            meta.hide_render = True
            meta.hide_set(True)
            layer.objects.active = rig
            rig.select_set(True)
            layer.update()
            return rig, meta
        except Exception:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            # Rigify can fail after creating its target and hidden widgets.
            _clear_duplicate_data(data, widgets)
            created = [meta, data.rigify_target_rig, *widgets.objects]
            blocks = {obj.data for obj in created if obj is not None}
            ui = data.rigify_rig_ui
            for obj in created:
                if obj is not None:
                    bpy.data.objects.remove(obj, do_unlink=True)
            for block in blocks:
                if block.users == 0:
                    store = bpy.data.armatures if isinstance(block, bpy.types.Armature) else bpy.data.meshes
                    store.remove(block)
            bpy.data.collections.remove(widgets)
            if ui is not None and ui.users == int(ui.use_fake_user):
                bpy.data.texts.remove(ui)
            for obj in selected:
                obj.select_set(True)
            layer.objects.active = active
            raise
        finally:
            layer.active_layer_collection = previous_layer
