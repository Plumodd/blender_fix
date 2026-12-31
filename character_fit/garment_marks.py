"""Optional face overrides. Only the edit-mode operator writes to the source."""
import bmesh
import bpy
from bpy.props import EnumProperty
import numpy as np


ATTRIBUTE = "CF_Garment"
_VALUES = {"STATIC": 1, "BODY": -1, "AUTO": 0}
_CONFLICT = "CF_Garment 冲突，保留原值，使用自动分区"


def _attribute(mesh):
    attr = mesh.attributes.get(ATTRIBUTE)
    if attr is not None and (attr.domain != 'FACE' or attr.data_type != 'INT'):
        raise ValueError(_CONFLICT)
    return attr


def _read(mesh):
    """Read the live edit mesh or the saved face order without flushing either."""
    attr = _attribute(mesh)
    if attr is None:
        return None
    if mesh.is_editmode:
        faces = bmesh.from_edit_mesh(mesh).faces
        layer = faces.layers.int.get(ATTRIBUTE)
        if layer is None:
            raise ValueError(_CONFLICT)
        values = np.fromiter((face[layer] for face in faces), np.int32, len(faces))
    else:
        values = np.empty(len(attr.data), dtype=np.int32)
        attr.data.foreach_get("value", values)
    if np.any((values < -1) | (values > 1)):
        raise ValueError(_CONFLICT)
    return values


def override(source, auto_mask):
    """Return an independent face mask. True is static, False follows the body."""
    mesh = getattr(source, "data", source)
    result = np.array(auto_mask, dtype=np.bool_, copy=True)
    count = len(bmesh.from_edit_mesh(mesh).faces) if mesh.is_editmode else len(mesh.polygons)
    if result.shape != (count,):
        raise ValueError("自动分区与原始网格面数不匹配。")
    try:
        values = _read(mesh)
    except ValueError:
        # An unrelated artist attribute with the same name is not a mark.
        return result
    if values is not None:
        result[values == 1] = True
        result[values == -1] = False
    return result


def _blocked(obj):
    if obj.get("cf_result"):
        return "请先对照原件，再编辑服装分区"
    mesh = obj.data
    if not obj.is_editable or not mesh.is_editable:
        return "请在可编辑的本地副本上标记"
    if mesh.users - int(mesh.use_fake_user) > 1:
        return "网格由多个物体共享，请先创建单用户副本"
    return ""


class CF_OT_garment_mark(bpy.types.Operator):
    bl_idname = "character_fit.garment_mark"
    bl_label = "标记选中面的服装分区"
    bl_options = {'UNDO', 'INTERNAL'}

    action: EnumProperty(items=[
        ('STATIC', "静态服装", "所选面按静态服装处理"),
        ('BODY', "标为身体", "所选面随身体运动"),
        ('AUTO', "还原自动", "清除所选面的手动分区，恢复自动识别"),
    ], options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return {
            'STATIC': "生成时分离为独立服装，不随骨架运动。仅标记活动原件的选中面，可撤销",
            'BODY': "生成时选中面随身体运动。仅标记活动原件的选中面，可撤销",
            'AUTO': "清除选中面的标记，全部还原后移除分区属性，可撤销",
        }[properties.action]

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'
                and obj.data.is_editmode and obj == context.edit_object)

    def execute(self, context):
        if not self.properties.is_property_set("action"):
            return {'CANCELLED'}
        obj = context.active_object
        reason = _blocked(obj)
        if reason:
            self.report({'WARNING'}, reason)
            return {'CANCELLED'}
        mesh = obj.data
        bm = bmesh.from_edit_mesh(mesh)
        if not any(f.select and not f.hide for f in bm.faces):
            self.report({'WARNING'}, "请先选择要标记的面")
            return {'CANCELLED'}
        try:
            values = _read(mesh)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        value = _VALUES[self.action]
        layers = bm.faces.layers.int
        if values is None:
            if value == 0:
                return {'CANCELLED'}
            layer = layers.new(ATTRIBUTE)
        else:
            layer = layers[ATTRIBUTE]
        # Adding a BMesh layer may invalidate stored BMFace references.
        changed = 0
        for face in bm.faces:
            if face.select and not face.hide and face[layer] != value:
                face[layer] = value
                changed += 1
        if value == 0 and not any(face[layer] for face in bm.faces):
            layers.remove(layer)
        elif not changed:
            return {'CANCELLED'}
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f"已更新 {changed} 个面的服装分区" if changed else "已清理空分区标记")
        return {'FINISHED'}


def draw(layout, context):
    obj = context.active_object
    if not obj or obj.type != 'MESH' or context.mode not in {'OBJECT', 'EDIT_MESH'}:
        return
    reason = _blocked(obj)
    if reason:
        if context.mode == 'EDIT_MESH':
            layout.label(text=reason, icon='INFO')
        return
    mesh = obj.data
    try:
        if context.mode == 'OBJECT':
            values = _read(mesh)
        else:
            # Don't scan a dense edit mesh on each redraw. Validate values on click.
            _attribute(mesh)
    except ValueError as exc:
        layout.label(text=str(exc), icon='ERROR')
        return
    if context.mode == 'OBJECT':
        if values is not None:
            static, body = np.count_nonzero(values == 1), np.count_nonzero(values == -1)
            layout.label(text=f"手动分区 · 静态 {static:,} 面 · 身体 {body:,} 面")
        layout.label(text="可选 · Tab 进入编辑模式，选面标记服装", icon='FACESEL')
        return
    layout.label(text=f"服装分区 · 仅修改原件选中的 {mesh.total_face_sel:,} 个面")
    row = layout.row(align=True)
    row.enabled = mesh.total_face_sel > 0
    for action, label in (('STATIC', "静态服装"), ('BODY', "标为身体"), ('AUTO', "还原自动")):
        row.operator(CF_OT_garment_mark.bl_idname, text=label).action = action


CLASSES = (CF_OT_garment_mark,)
