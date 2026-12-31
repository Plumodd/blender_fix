"""Preview the bundled add-on in this Blender process without saving preferences."""
from math import sqrt
from pathlib import Path
import sys

import bpy
from mathutils import Quaternion, Vector


def shade_example(body):
    """Approximate the baked diffuse look for the local MMD examples only."""
    bpy.context.scene.view_settings.view_transform = 'Standard'
    for mat in body.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nodes = mat.node_tree.nodes
        shader = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if not shader:
            continue
        color = shader.inputs['Base Color']
        if color.links:
            mat.node_tree.links.new(color.links[0].from_socket, shader.inputs['Emission Color'])
        else:
            shader.inputs['Emission Color'].default_value = color.default_value
        shader.inputs['Emission Strength'].default_value = .82
        shader.inputs['Specular IOR Level'].default_value = .04
        if mat.surface_render_method == 'BLENDED':
            mat.use_transparency_overlap = False
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            shading = area.spaces.active.shading
            shading.studiolight_intensity = .22
            shading.studiolight_background_alpha = 0.


def _load_glb():
    # Only the GLB launcher explicitly requests an empty factory scene. Opening
    # a .blend or running this script in the text editor must never clear it.
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args or args[0] != "--cf-import-glb":
        return
    # Blender 4.5 may already mark an untouched factory startup as dirty.
    defaults = {("Cube", 'MESH'), ("Light", 'LIGHT'), ("Camera", 'CAMERA')}
    objects = {(obj.name, obj.type) for obj in bpy.data.objects}
    if (len(args) != 2 or "--factory-startup" not in sys.argv
            or "--disable-autoexec" not in sys.argv or bpy.data.filepath
            or len(bpy.data.scenes) != 1 or objects != defaults):
        raise RuntimeError("请通过 GLB 同目录下的 .cmd 在新会话启动。")
    source = Path(args[1])
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise FileNotFoundError(source)
    # Opening a GLB from Python otherwise leaves Blender's default splash
    # covering the model. Only change this fresh factory session.
    dirty = bpy.context.preferences.is_dirty
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.is_dirty = dirty
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    if bpy.ops.import_scene.gltf(filepath=str(source), merge_vertices=False,
                                 import_pack_images=True) != {'FINISHED'}:
        raise RuntimeError(f"无法导入 {source.name}")
    body = max((o for o in bpy.context.scene.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    shade_example(body)


def _register():
    if hasattr(bpy.types.Scene, "cf_settings"):
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import character_fit
        character_fit.register()
    finally:
        sys.path.pop(0)


def _frame():
    ctx = bpy.context
    rig = next((o for o in ctx.view_layer.objects if o.type == 'ARMATURE'
                and o.get("cf_version") and o.get("cf_visible", True)), None)
    if rig:
        ctx.scene.cf_settings.last_rig = rig
        if ctx.mode == 'OBJECT':
            ctx.view_layer.objects.active = rig
            bpy.ops.character_fit.pose()
        if (ctx.mode == 'POSE' and ctx.active_object == rig and rig.get("cf_static_clothes")
                and not ctx.selected_pose_bones and hasattr(bpy.types, "CHARACTER_FIT_OT_select_control")
                and bpy.ops.character_fit.select_control.poll()):
            bpy.ops.character_fit.select_control(part='FOOT_L')
        body = rig.get("cf_body")
    else:
        body = ctx.active_object
    ctx.view_layer.update()
    if not body or body.type != 'MESH':
        return Vector((0, 0, .9)), 1.8, 1.6
    points = [body.matrix_world @ Vector(p) for p in body.bound_box]
    lo, hi = (Vector([fn(v[i] for v in points) for i in range(3)]) for fn in (min, max))
    return lo.lerp(hi, .5), hi.z - lo.z, hi.x - lo.x


def _show_panel():
    center, height, span = _frame()
    for area in bpy.context.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        space = area.spaces.active
        space.show_region_ui = True
        space.shading.type = 'MATERIAL'
        overlay = space.overlay
        overlay.show_floor = overlay.show_axis_x = overlay.show_axis_y = False
        overlay.show_cursor = overlay.show_relationship_lines = False
        view = space.region_3d
        view.view_perspective = 'ORTHO'
        view.view_rotation = Quaternion((sqrt(.5), sqrt(.5), 0., 0.))
        panel = next((r for r in area.regions if r.type == 'UI'), None)
        sidebar = max(295, panel.width if panel else 0)
        width = max(1, area.width)
        distance = max(2.48 * height / 1.8, 1.48 * height / 1.8 * width / max(1, area.height - 96),
                       .83 * span * width / max(width * .3, width - sidebar - 55))
        view.view_distance = distance
        view.view_location = center + Vector((.69 * sidebar * distance / width, 0, 0))
        area.tag_redraw()
    bpy.app.timers.register(_select_tab, first_interval=.4)


def _select_tab():
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            for region in area.regions:
                if region.type == 'UI' and hasattr(region, "active_panel_category"):
                    try:
                        region.active_panel_category = "角色绑定"
                    except (AttributeError, RuntimeError, TypeError):
                        pass
            area.tag_redraw()


if __name__ == "__main__":
    _load_glb()
    _register()
    if not bpy.app.background:
        bpy.app.timers.register(_show_panel, first_interval=.5)
