bl_info = {
    "name": "Character Fit · 人体布线与绑定",
    "author": "Character Fit",
    "version": (0, 4, 0),
    "blender": (4, 5, 0),
    "location": "3D 视图 > N > 角色绑定",
    "description": "A / T 姿人体四边面模板拟合、Rigify 控制器、十指和面部蒙皮",
    "category": "Rigging",
}

import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import garment_marks, pipeline, pose_tools, wardrobe


class CF_Settings(PropertyGroup):
    mode: EnumProperty(name="输出", items=[
        ('AUTO', "自动布线", "有分层服饰时保形合并三角面，普通人体使用四边面模板"),
        ('KEEP', "保留原网格", "复制原始网格，保留 UV、材质与形态键，并投射权重"),
        ('RETOPO', "人体模板", "新建 13,378 个四边面的身体，使用模板 UV 和材质"),
    ], default='AUTO')
    iterations: IntProperty(name="贴合迭代", default=8, min=1, max=20)
    knee_rings: BoolProperty(name="重建膝部环线", default=True,
        description="识别连续腿面后重新采样膝部四边面并插值 UV。需要保持原顶点编号时关闭")
    static_clothes: BoolProperty(name="服装静置，留待解算", default=True,
        description="把识别出的衣料分离到独立对象，保留原位和原拓扑。关闭后服装参与蒙皮和关节修形")
    include_selected: BoolProperty(name="绑定同选的衣服和分件", default=False,
        description="最后选中身体，让身体成为活动物体。其余选中网格复制后投射权重")
    eyes: BoolProperty(name="生成带瞳孔的眼球", default=True,
        description="若同时绑定了自带的眼球，请关闭此项")
    guides: PointerProperty(type=bpy.types.Collection)
    last_rig: PointerProperty(type=bpy.types.Object)


class CF_OT_build(Operator):
    bl_idname = "character_fit.build"
    bl_label = "一键布线并绑定"
    bl_description = "在新集合创建人物并隐藏原件，结果可撤销"
    bl_options = {'REGISTER', 'UNDO'}
    manual: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        window = context.window
        try:
            if window:
                window.cursor_modal_set('WAIT')
            with pipeline.transaction(context):
                status, warning = pipeline.build(context, self.manual)
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, str(exc) or type(exc).__name__)
            return {'CANCELLED'}
        finally:
            if window:
                window.cursor_modal_restore()
        self.report({'WARNING'} if warning else {'INFO'}, status)
        return {'FINISHED'}


class CF_OT_guides(Operator):
    bl_idname = "character_fit.guides"
    bl_label = "识别并显示 25 个定位点"
    bl_description = "可选校准。用 G 移动球形定位点，再按定位点生成"
    bl_options = {'REGISTER', 'UNDO'}
    clear: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        cfg = context.scene.cf_settings
        if self.clear:
            pipeline.clear_guides(cfg)
            return {'FINISHED'}
        if cfg.guides:
            self.report({'WARNING'}, "已经有定位点，请先完成校准或清除。")
            return {'CANCELLED'}
        try:
            with pipeline.transaction(context):
                warning = pipeline.mark(context)
            if warning:
                self.report({'WARNING'}, warning)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc) or type(exc).__name__)
            return {'CANCELLED'}


def _rig(context):
    obj = context.active_object
    if obj and obj.get("cf_static"):
        for other in context.view_layer.objects:
            if other.type == 'ARMATURE' and other.get("cf_version") and obj in wardrobe.garments(other):
                return other
    for candidate in (obj, obj.parent if obj else None, context.scene.cf_settings.last_rig):
        if (candidate and candidate.type == 'ARMATURE' and candidate.get("cf_version")
                and candidate.name in context.view_layer.objects):
            return candidate
    return None


class CF_OT_show(Operator):
    bl_idname = "character_fit.show"
    bl_label = "对照原件"
    bl_description = "在原件和生成结果之间切换，同步当前视图层和渲染可见性"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and _rig(context) is not None

    def execute(self, context):
        rig = _rig(context)
        pipeline.set_result_visible(rig, not rig.get("cf_visible", True))
        context.scene.cf_settings.last_rig = rig
        active = rig if rig.get("cf_visible") else rig.get("cf_src_0")
        if active and active.name in context.view_layer.objects:
            active.select_set(True)
            context.view_layer.objects.active = active
        return {'FINISHED'}


class CF_OT_pose(Operator):
    bl_idname = "character_fit.pose"
    bl_label = "开始摆姿势"
    bl_description = "选中输出骨架并进入姿态模式"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and _rig(context) is not None

    def execute(self, context):
        rig = _rig(context)
        if not rig.get("cf_visible"):
            pipeline.set_result_visible(rig, True)
        for obj in context.selected_objects:
            obj.select_set(False)
        rig.hide_set(False)
        rig.select_set(True)
        context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='POSE')
        return {'FINISHED'}


class CF_OT_preview(Operator):
    bl_idname = "character_fit.preview"
    bl_label = "切换服装预览"
    bl_description = "只改变当前视图层的显示，保留当前姿势、原始物体和渲染选择"
    bl_options = {'UNDO'}
    mode: EnumProperty(items=[
        ('ALL', "含服装", "身体随动，衣服独立留在原位"),
        ('BODY', "仅身体", "查看实际绑定的部分，原服装下可能没有完整身体"),
        ('CLOTH', "仅服装", "查看分离的衣物，保留当前身体姿势"),
        ('PROXY', "动作替身", "只预览完整拟合模板，替身默认不渲染，未启用碰撞"),
    ], options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        rig = _rig(context)
        return bool(context.mode in {'OBJECT', 'POSE'} and rig
                    and rig.get("cf_visible") and rig.get("cf_cloth_count"))

    def execute(self, context):
        rig = _rig(context)
        if self.mode == 'PROXY' and not rig.get("cf_pose_proxy"):
            self.report({'WARNING'}, "没有可用的动作替身。")
            return {'CANCELLED'}
        if context.mode == 'OBJECT' and context.active_object != rig:
            for obj in context.selected_objects:
                obj.select_set(False)
            rig.select_set(True)
            context.view_layer.objects.active = rig
        wardrobe.view(rig, context.view_layer, self.mode)
        return {'FINISHED'}


class CF_OT_select_clothes(Operator):
    bl_idname = "character_fit.select_clothes"
    bl_label = "选中静态服装"
    bl_description = "切至物体模式，选中已分离的衣物，保留当前姿势，不添加模拟"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return CF_OT_preview.poll(context)

    def execute(self, context):
        rig = _rig(context)
        pieces = [obj for obj in wardrobe.garments(rig) if obj.name in context.view_layer.objects
                  and not obj.hide_select and not obj.hide_viewport]
        if not pieces:
            self.report({'WARNING'}, "当前视图层没有可选的服装。")
            return {'CANCELLED'}
        if context.mode == 'POSE':
            bpy.ops.object.mode_set(mode='OBJECT')
        wardrobe.view(rig, context.view_layer, 'CLOTH')
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in pieces:
            obj.select_set(True)
        context.view_layer.objects.active = pieces[0]
        context.scene.cf_settings.last_rig = rig
        return {'FINISHED'}


class CF_PT_setup(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "角色绑定"
    bl_label = "Character Fit"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.cf_settings
        if context.mode == 'EDIT_MESH':
            garment_marks.draw(layout, context)
            if not cfg.static_clothes:
                layout.label(text="回物体模式开启「服装静置」生效", icon='INFO')
            return
        if context.mode != 'OBJECT':
            if context.mode == 'POSE' and _rig(context):
                layout.label(text="姿态模式 · 在下方单选手脚", icon='POSE_HLT')
            else:
                layout.label(text="切回物体模式可生成或校准", icon='INFO')
            return
        if context.active_object and context.active_object.get("cf_static"):
            layout.label(text="已选静态服装 · 另行设置解算", icon='MOD_CLOTH')
            return
        layout.label(text="A / T 姿 · 面朝 −Y · Z 向上")
        if cfg.guides:
            src = cfg.guides.get("cf_source")
            layout.label(text="校准中 · " + (src.name if src else "原件缺失"), icon='EMPTY_AXIS')
        else:
            obj = context.active_object
            layout.label(text=obj.name if obj and obj.type == 'MESH' else "请选中完整身体网格",
                         icon='MESH_DATA')
        layout.prop(cfg, "mode", expand=True)
        selected = cfg.guides.get("cf_source") if cfg.guides else context.active_object
        dressed = pipeline.costume.supported(selected)
        if (cfg.mode == 'AUTO' and cfg.static_clothes and selected
                and selected.type == 'MESH' and wardrobe.marked(selected)):
            layout.label(text="按手动分区保留原身体表面", icon='FACESEL')
        elif cfg.mode == 'AUTO' and pipeline.costume.prefer_copy(selected):
            if dressed:
                layout.label(text="服装分层 · 保护 UV 和表情区", icon='UV')
            elif pipeline.costume.layered(selected):
                layout.label(text="按分组推断部件 · 保留原材质", icon='UV')
            else:
                layout.label(text="含形态键 · 自动保留原网格", icon='SHAPEKEY_DATA')
        elif cfg.mode != 'KEEP':
            layout.label(text="新 UV 和灰模材质 · 13,378 四边面", icon='UV')
            if dressed:
                layout.label(text="使用人体模板，角色细节会变化", icon='INFO')
                if cfg.static_clothes:
                    layout.label(text="模板与原位衣服可能相交", icon='ERROR')
            layout.prop(cfg, "eyes")
        else:
            layout.label(text="保留原 UV、材质和形态键", icon='UV')
        layout.prop(cfg, "static_clothes")
        if cfg.static_clothes:
            if cfg.mode == 'KEEP':
                layout.label(text="服装分离后顶点编号会变化", icon='INFO')
            if not cfg.guides:
                garment_marks.draw(layout, context)
        if not cfg.guides:
            layout.prop(cfg, "include_selected",
                        text="同选网格也静置" if cfg.static_clothes else "绑定同选的衣服和分件")
            if cfg.include_selected:
                layout.label(text="最后选中身体，其余网格静置" if cfg.static_clothes
                             else "最后选中身体，其他网格转权重")
        layout.prop(cfg, "iterations", slider=True)
        fallback = cfg.guides and cfg.guides.get("cf_method") == 'SURFACE'
        if fallback and pipeline.costume.layered(selected) and cfg.mode != 'RETOPO':
            layout.label(text="分层识别失败，保留原网格", icon='INFO')
            layout.label(text="将跳过服装膝部环线和修形")
        elif cfg.mode == 'AUTO':
            layout.prop(cfg, "knee_rings")
        layout.separator()
        if cfg.guides:
            layout.label(text="G 移动球形定位点后生成")
            row = layout.row()
            row.scale_y = 1.55
            row.operator("character_fit.build", text="按定位点生成", icon='ARMATURE_DATA').manual = True
            layout.operator("character_fit.guides", text="清除本次定位点", icon='X').clear = True
        else:
            col = layout.column(align=True)
            row = col.row()
            row.scale_y = 1.6
            label = "复制并自动绑定" if cfg.mode == 'KEEP' else "一键布线并绑定"
            row.operator("character_fit.build", text=label, icon='ARMATURE_DATA').manual = False
            col.operator("character_fit.guides", icon='EMPTY_AXIS').clear = False


class CF_PT_animate(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "角色绑定"
    bl_label = "姿态与表情"

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'POSE'} and _rig(context) is not None

    def draw(self, context):
        layout = self.layout
        rig = _rig(context)
        pose = rig.pose.bones
        visible = rig.get("cf_visible", True)
        layout.label(text=rig.name, icon='ARMATURE_DATA')
        if visible:
            pose_tools.draw(layout, context, rig)
        if visible and rig.get("cf_cloth_count"):
            box = layout.box()
            box.label(text=f"静态服装 · {rig['cf_cloth_faces']:,} 面", icon='MOD_CLOTH')
            current = rig.get("cf_preview", "ALL")
            grid = box.grid_flow(columns=2, even_columns=True, align=True)
            for key, label in (('ALL', "含服装"), ('CLOTH', "仅服装"),
                               ('BODY', "仅身体"), ('PROXY', "动作替身")):
                if key != 'PROXY' or rig.get("cf_pose_proxy"):
                    grid.operator("character_fit.preview", text=label, depress=key == current).mode = key
            box.operator("character_fit.select_clothes", icon='RESTRICT_SELECT_OFF')
            if current == 'PROXY':
                box.label(text="预览替身 · 未启用碰撞和渲染")
            elif current == 'BODY':
                box.label(text="原服装下面可能缺面", icon='INFO')
            elif current == 'CLOTH':
                box.label(text="只看衣物 · 未启动解算")
            else:
                box.label(text="仅身体随动 · 衣服留在原位")
        if rig.get("cf_method") == "GROUPS":
            layout.label(text="按几何分组推断 · 请检查服饰", icon='INFO')
        if context.mode == 'OBJECT':
            layout.operator("character_fit.show", text="对照原件" if visible else "返回结果",
                            icon='HIDE_OFF')
            if not visible:
                return
            body = rig.get("cf_body")
            if body:
                layout.prop(body, "show_wire", text="显示身体布线")
            if rig.get("cf_joined"):
                layout.label(text=f"合并生成 {rig['cf_joined']:,} 个四边面")
            layout.label(text=f"模板拟合 P95 · 身高的 {rig.get('cf_p95', 0):.2%}")
            overlaps = rig.get("cf_intersections", 0)
            if overlaps:
                layout.label(text=f"模板有 {overlaps} 对相交面", icon='ERROR')
            layout.operator("character_fit.pose", icon='POSE_HLT')
        fitted = [s for s in (".L", ".R") if rig.get("cf_knee" + s)]
        if fitted:
            label = "双膝" if len(fitted) == 2 else ("左膝" if fitted[0] == ".L" else "右膝")
            layout.label(text=label + "随角度自动修形", icon='DRIVER')
            if rig.get("cf_knee_strips"):
                layout.label(text=f"膝部重建 · {rig['cf_knee_quads']} 个四边面")
        if "CF-face" not in pose:
            layout.label(text="此骨架缺少表情控制", icon='ERROR')
            return
        if rig.get("cf_face_keys"):
            layout.label(text="使用角色原始表情键", icon='SHAPEKEY_DATA')
        col = layout.column(align=True)
        for key, name in (("blink.L", "左眼闭合"), ("blink.R", "右眼闭合"),
                          ("smile", "微笑"), ("jaw_open", "张嘴")):
            col.prop(pose["CF-face"], f'["{key}"]', text=name, slider=True)
        layout.label(text="0 为 IK · 1 为 FK")
        for key, label in (("upper_arm_parent", "臂"), ("thigh_parent", "腿")):
            row = layout.row(align=True)
            for side, prefix in ((".L", "左"), (".R", "右")):
                bone = pose.get(key + side)
                if bone and "IK_FK" in bone:
                    row.prop(bone, '["IK_FK"]', text=prefix + label, slider=True)
        for name in ("CF · 手指 FK", "CF · 表情", "CF · 视线"):
            group = rig.data.collections_all.get(name)
            if group:
                layout.prop(group, "is_visible", text=name[5:] + "控制器")


CLASSES = (CF_Settings, CF_OT_build, CF_OT_guides, CF_OT_show, CF_OT_pose, CF_OT_preview,
           CF_OT_select_clothes,
           *pose_tools.CLASSES, *garment_marks.CLASSES,
           CF_PT_setup, CF_PT_animate)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cf_settings = PointerProperty(type=CF_Settings)


def unregister():
    del bpy.types.Scene.cf_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
