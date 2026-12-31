"""Pose-mode shortcuts that select existing controls without switching a limb."""

import bpy
from bpy.props import EnumProperty


_PARTS = (
    ("HAND_L", "左手", "单选左手 IK 目标或左肘 FK 控制骨"),
    ("HAND_R", "右手", "单选右手 IK 目标或右肘 FK 控制骨"),
    ("FOOT_L", "左脚", "单选左脚 IK 目标或左膝 FK 控制骨"),
    ("FOOT_R", "右脚", "单选右脚 IK 目标或右膝 FK 控制骨"),
    ("TORSO", "躯干", "单选躯干控制骨"),
    ("HEAD", "头部", "单选头部控制骨"),
)
_LIMBS = {
    "HAND": ("upper_arm_parent", "hand_ik", "forearm_fk", "手", "肘"),
    "FOOT": ("thigh_parent", "foot_ik", "shin_fk", "脚", "膝"),
}


def _target(pose, part):
    """Use the dominant control for a blended limb, leaving the blend untouched."""
    if part in ("TORSO", "HEAD"):
        return pose.get(part.lower()), "躯干" if part == "TORSO" else "头部", None
    kind, side = part.split("_")
    parent, ik, fk, tip, hinge = _LIMBS[kind]
    prefix = "左" if side == "L" else "右"
    master = pose.get(parent + "." + side)
    if not master or "IK_FK" not in master:
        return None, prefix + tip, None
    value = master["IK_FK"]
    use_fk = value >= .5
    label = prefix + (hinge + " FK" if use_fk else tip + " IK")
    return pose.get((fk if use_fk else ik) + "." + side), label, value


def _available(ctrl):
    if not ctrl or ctrl.bone.hide or ctrl.bone.hide_select:
        return False
    groups = ctrl.bone.collections
    return not groups or any(group.is_visible_effectively for group in groups)


class CF_OT_select_control(bpy.types.Operator):
    bl_idname = "character_fit.select_control"
    bl_label = "单选控制骨"
    bl_description = "取消多选，只选中当前模式对应的控制骨，保留姿势和 IK/FK 值"
    bl_options = {'UNDO'}

    part: EnumProperty(items=_PARTS, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        rig = context.active_object
        return bool(context.mode == 'POSE' and rig and rig.type == 'ARMATURE'
                    and rig.get("cf_version"))

    def execute(self, context):
        rig = context.active_object
        ctrl, label, _ = _target(rig.pose.bones, self.part)
        if not _available(ctrl):
            self.report({'WARNING'}, label + " 控制骨缺失、隐藏或不可选")
            return {'CANCELLED'}
        bpy.ops.pose.select_all(action='DESELECT')
        rig.data.bones.active = ctrl.bone
        ctrl.bone.select = True
        return {'FINISHED'}


def _can_lift(ctrl, blend):
    if blend != 0. or not _available(ctrl) or ctrl.lock_location[2]:
        return False
    anim = ctrl.id_data.animation_data
    driver = anim and anim.drivers.find(ctrl.path_from_id("location"), index=2)
    return not ctrl.is_property_readonly("location") and (not driver or driver.mute)


def _hint(col, active, count, targets):
    if count > 1:
        col.label(text=f"已选 {count} 根，点上方按钮改为单选", icon='ERROR')
        if active and all(active.lock_location):
            col.label(text="当前骨锁定移动，G 可能移动其他骨")
        return
    if not active or not count:
        col.label(text="点上方按钮，再把鼠标移入视图", icon='INFO')
        return
    col.label(text=active.name, icon='BONE_DATA')
    name = active.name
    for part, (ctrl, label, blend) in targets.items():
        if blend is None:
            continue
        kind, side = part.split("_")
        _, ik, fk, *_ = _LIMBS[kind]
        if name in (ik + "." + side, fk + "." + side):
            if active != ctrl:
                col.label(text="模式已变，请点「" + label + "」重选", icon='INFO')
                return
            if 0. < blend < 1.:
                col.label(text="当前为 IK/FK 混合，动作会减弱", icon='INFO')
            break
    if name == "CF-face":
        col.label(text="请用下方的表情滑杆", icon='INFO')
        return
    if all(active.lock_location) and all(active.lock_rotation):
        col.label(text="移动和旋转已锁定，请用上方按钮")
        return
    if name.startswith("foot_ik.") and active.lock_location[2]:
        col.label(text="脚部 Z 轴移动已锁定", icon='LOCKED')
        return
    if all(active.lock_location):
        hand = targets.get("HAND_" + name[-1]) if name.startswith("CF-palm.") else None
        tip = "，整手请选" + hand[1] if hand and hand[2] == 0. else ""
        col.label(text="移动已锁定，G 无效" + tip, icon='LOCKED')
    if name.startswith(("forearm_fk.", "shin_fk.")):
        action, reset = "R X X 弯曲", "Alt+R 复位旋转"
    elif name == "head" or all(active.lock_location):
        action, reset = "R 旋转", "Alt+R 复位旋转"
    else:
        action = "G 移动" if not name.startswith("foot_ik.") else "G Z 抬脚"
        reset = "Alt+G 复位位置"
    col.label(text="鼠标移入视图，按 " + action)
    col.label(text="Esc 取消本次操作 · " + reset)


def draw(layout, context, rig):
    if context.mode != 'POSE' or context.active_object != rig or not rig.get("cf_version"):
        return
    pose = rig.pose.bones
    targets = {part: _target(pose, part) for part, _, _ in _PARTS}
    selected = context.selected_pose_bones or ()
    active = context.active_pose_bone
    if active not in selected:
        active = None
    box = layout.box()
    box.label(text="单选控制骨", icon='RESTRICT_SELECT_OFF')
    grid = box.column(align=True)
    for index, (part, (ctrl, label, _)) in enumerate(targets.items()):
        if index % 2 == 0:
            row = grid.row(align=True)
        cell = row.row(align=True)
        cell.enabled = _available(ctrl)
        pressed = len(selected) == 1 and active is not None and active == ctrl
        cell.operator(CF_OT_select_control.bl_idname, text=label, depress=pressed).part = part
    _hint(box.column(align=True), active, len(selected), targets)
    box.label(text="抬脚 · 拖动局部 Z 值（仅 IK）")
    row = box.row(align=True)
    for side, label in (("L", "左脚"), ("R", "右脚")):
        ctrl = pose.get("foot_ik." + side)
        cell = row.row(align=True)
        cell.enabled = _can_lift(ctrl, targets["FOOT_" + side][2])
        if ctrl:
            cell.prop(ctrl, "location", index=2, text=label)
        else:
            cell.label(text=label + "缺失")


CLASSES = (CF_OT_select_control,)
