"""Detach simulation inputs in the source's rest space, before skinning.

The unmodified mesh is kept for calibration. The mesh for simulation keeps
the source polygons, material slots and UVs. Only the animated complement
goes through the knee remesher. No handler is needed when opening the file.
"""
import numpy as np

from . import costume, garment_marks, garment_regions, mesh_subset


def _ours(mesh):
    marker = mesh.attributes.get(garment_marks.ATTRIBUTE)
    if marker and marker.domain == 'FACE' and marker.data_type == 'INT':
        if np.isin(costume._read(marker.data, "value"), (-1, 0, 1)).all():
            return marker
    return None


def marked(source):
    return bool(_ours(source.data))


def clear_marks(mesh):
    # The source keeps the user's face overrides for the next build.
    marker = _ours(mesh)
    if marker:
        mesh.attributes.remove(marker)


def classify(source, points, joints, profile):
    if len(source.material_slots) < 2:
        auto = np.zeros(len(source.data.polygons), dtype=bool)
    else:
        auto = garment_regions.classify(source, points, joints,
                                        profile.materials if profile is not None else None)
    mask = garment_marks.override(source, auto)
    if mask.all():
        raise ValueError("所有面都标成了服装。请在编辑模式选出身体并标记为随动。")
    return mask if mask.any() else None


def local_copy(group, source, prefix):
    # Record the evaluated world transform before stripping parenting.
    world = source.matrix_world.copy()
    obj = source.copy()
    obj.data = source.data.copy()
    group.objects.link(obj)
    obj.name = prefix + source.name
    obj.animation_data_clear()
    obj.constraints.clear()
    obj.parent = None
    obj.parent_type = 'OBJECT'
    obj.parent_bone = ""
    obj.matrix_world = world
    obj["cf_result"] = True
    return obj


def _remap(mesh, source_ids, rebuilt):
    existing = mesh.attributes.get("CF_SourceIndex")
    if existing:
        if not rebuilt:
            # Avoid overwriting the artist's attribute of the same name.
            return
        mapping = costume._read(existing.data, "value")
        keep = mapping >= 0
        mapping[keep] = source_ids[mapping[keep]]
    else:
        existing = mesh.attributes.new("CF_SourceIndex", 'INT', 'POINT')
        mapping = np.asarray(source_ids, dtype=np.int32)
    existing.data.foreach_set("value", np.ascontiguousarray(mapping, dtype=np.int32))


def body_priority(mesh, mask, profile):
    """A shoulder shared with cloth must use the label on its body side."""
    corners = costume._read(mesh.loops, "vertex_index")
    degree = costume._read(mesh.polygons, "loop_total")
    is_body = np.repeat(~mask, degree)
    ids = corners[is_body]
    mats = np.repeat(costume._read(mesh.polygons, "material_index"), degree)[is_body]
    profile.labels[ids[::-1]] = mats[::-1]
    detached = np.ones(len(mesh.vertices), dtype=bool)
    detached[ids] = False
    return detached


def keep_animated(obj, mask, points, projected, profile):
    mapping = mesh_subset.retain(obj, ~mask)
    if profile is not None:
        # Profile.apply already used the complete hand landmarks. Rebuild
        # incident-face labels in case the cut split a shared material seam.
        profile.labels = costume.labels(obj.data)
    return mapping, points[mapping], [projected[i] for i in mapping.tolist()]


def remap_body(obj, rig, mapping):
    if mapping is not None:
        _remap(obj.data, mapping, bool(rig.get("cf_knee_strips")))


def detach(group, rig, source, mask=None):
    """Make an independent copy, never parent to the armature, even at root."""
    obj = local_copy(group, source, "CF · 静态服装 · ")
    mesh = obj.data
    # A copy of an object may retain a modifier, action or bone constraint
    # from the input. Keep artist groups (including future pin masks), but
    # never let a modifier from a previous setup evaluate on this cut mesh.
    obj.modifiers.clear()
    mesh.animation_data_clear()
    if mesh.shape_keys:
        if mesh.shape_keys == source.data.shape_keys:
            raise ValueError("服装形态键没有独立复制，已取消生成。")
        mesh.shape_keys.animation_data_clear()
    clear_marks(mesh)
    if mask is not None:
        source_ids = mesh_subset.retain(obj, mask)
        _remap(mesh, source_ids, False)
    obj["cf_static"] = True
    obj["cf_original"] = source
    index = rig.get("cf_cloth_count", 0)
    rig["cf_cloth_" + str(index)] = obj
    rig["cf_cloth_count"] = index + 1
    rig["cf_cloth_faces"] = rig.get("cf_cloth_faces", 0) + len(mesh.polygons)
    return obj


def garments(rig):
    for i in range(rig.get("cf_cloth_count", 0)):
        obj = rig.get("cf_cloth_" + str(i))
        if obj:
            yield obj


def view(rig, layer, mode=None, rendering=False):
    """Viewport isolation does not silently change what a render contains."""
    if mode is not None:
        rig["cf_preview"] = mode
    mode = rig.get("cf_preview", "ALL")
    visible = rig.get("cf_visible", True)
    proxy = rig.get("cf_pose_proxy")
    if mode == 'PROXY' and not proxy:
        mode = 'ALL'

    def sync_render(obj):
        if not rendering:
            return
        if obj == proxy:
            obj.hide_render = True
        elif not visible:
            if "cf_render_before_hide" not in obj:
                obj["cf_render_before_hide"] = obj.hide_render
            obj.hide_render = True
        elif "cf_render_before_hide" in obj:
            obj.hide_render = bool(obj["cf_render_before_hide"])
            del obj["cf_render_before_hide"]

    for obj in rig.children:
        if obj.get("cf_result") and obj.name in layer.objects:
            show = (obj == proxy) if mode == 'PROXY' else (obj != proxy and mode != 'CLOTH')
            obj.hide_set(not (visible and show), view_layer=layer)
            sync_render(obj)
    for obj in garments(rig):
        if obj.name in layer.objects:
            obj.hide_set(not (visible and mode in {'ALL', 'CLOTH'}), view_layer=layer)
            sync_render(obj)
