"""blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P tests/pose_tools.py"""
from pathlib import Path
from types import SimpleNamespace
import math
import runpy
import sys

import bpy


ROOT = Path(__file__).resolve().parents[1]
CTX = bpy.context
assert bpy.app.background and not CTX.preferences.filepaths.use_scripts_auto_execute
sys.dont_write_bytecode = True
tools = runpy.run_path(str(ROOT / "character_fit" / "pose_tools.py"))


class Layout:
    """Record the sidebar's buttons, fields and labels without opening a window."""

    def __init__(self, items=None):
        self.items = [] if items is None else items
        self.enabled = True

    def row(self, **kwargs):
        return Layout(self.items)

    box = column = row

    def label(self, text, icon='NONE'):
        assert icon in bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items
        self.items.append(text)

    def operator(self, identifier, text, depress):
        assert identifier == 'character_fit.select_control'
        op = SimpleNamespace(text=text, enabled=self.enabled, pressed=depress)
        self.items.append(op)
        return op

    def prop(self, bone, prop, index, text):
        assert prop == "location" and index == 2
        self.items.append((bone.name, self.enabled))


def panel(rig):
    layout = Layout()
    tools['draw'](layout, CTX, rig)
    buttons = {op.part: op for op in layout.items if hasattr(op, "part")}
    assert len(buttons) == 6
    pressed = [op.part for op in buttons.values() if op.pressed]
    hints = " ".join(x for x in layout.items if isinstance(x, str))
    fields = dict(x for x in layout.items if isinstance(x, tuple))
    assert set(fields) == {"foot_ik.L", "foot_ik.R"}
    return buttons, pressed, hints, fields


def snapshot(rig):
    return {p.name: (tuple(p.location), tuple(p.rotation_quaternion), tuple(p.rotation_euler),
                     tuple(p.scale), p.get("IK_FK")) for p in rig.pose.bones}


def exercise(rig):
    pose = rig.pose.bones
    pick = bpy.ops.character_fit.select_control
    assert pick.poll() and not hasattr(bpy.types.Scene, "cf_settings")
    bpy.ops.pose.select_all(action='DESELECT')
    assert not panel(rig)[1]
    palm = pose["CF-palm.middle.L"].bone
    rig.data.bones.active = palm
    palm.select = True
    assert "G 无效" in panel(rig)[2] and "左手 IK" in panel(rig)[2]
    pose["hand_ik.R"].bone.select = True
    assert "已选 2 根" in panel(rig)[2] and not panel(rig)[1]
    pose["hand_ik.R"].location.z += .03
    pose["CF-middle.01.L"].rotation_euler.x = .32
    for part, name in (("HEAD", "head"), ("TORSO", "torso")):
        before = snapshot(rig)
        assert pick(part=part) == {'FINISHED'}
        assert CTX.active_pose_bone == pose[name] and CTX.selected_pose_bones == [pose[name]]
        assert snapshot(rig) == before
        assert panel(rig)[1] == [part]
    for side in ("L", "R"):
        suffix = "." + side
        for kind, parent, ik, fk in (("HAND", "upper_arm_parent", "hand_ik", "forearm_fk"),
                                     ("FOOT", "thigh_parent", "foot_ik", "shin_fk")):
            master = pose[parent + suffix]
            part = kind + "_" + side
            for blend in (0., .2, .5, .8, 1., 0.):
                master["IK_FK"] = blend
                rig.update_tag()
                CTX.view_layer.update()
                expected = pose[(ik if blend < .5 else fk) + suffix]
                palm.select = True
                pose["head"].bone.select = True
                before = snapshot(rig)
                assert pick(part=part) == {'FINISHED'}
                CTX.view_layer.update()
                assert CTX.active_pose_bone == expected and CTX.selected_pose_bones == [expected]
                assert snapshot(rig) == before
                buttons, pressed, hints, fields = panel(rig)
                assert buttons[part].enabled and pressed == [part]
                assert ("混合" in hints) == (0. < blend < 1.)
                assert ("G" if blend < .5 else "R X X") in hints
                assert "Esc" in hints and "Alt+" in hints
                assert fields["foot_ik" + suffix] == (kind == "HAND" or blend == 0.)
                assert fields["foot_ik." + ("R" if side == "L" else "L")]

    foot = pose["foot_ik.L"]
    assert pick(part='FOOT_L') == {'FINISHED'}
    foot.lock_location[2] = True
    assert not panel(rig)[3][foot.name] and "Z 轴移动已锁定" in panel(rig)[2]
    foot.lock_location[2] = False
    assert pick(part='HEAD') == {'FINISHED'}
    foot.bone.hide_select = True
    previous = CTX.active_pose_bone
    assert not panel(rig)[0]["FOOT_L"].enabled
    assert pick(part='FOOT_L') == {'CANCELLED'} and CTX.active_pose_bone == previous
    foot.bone.hide_select = False
    foot.bone.hide = True
    assert not panel(rig)[0]["FOOT_L"].enabled
    foot.bone.hide = False
    foot.driver_add("location", 2)
    assert not panel(rig)[3][foot.name]
    foot.driver_remove("location", 2)
    assert pick(part='FOOT_L') == {'FINISHED'}
    assert panel(rig)[3][foot.name]
    foot.location.z = .2
    CTX.view_layer.update()
    a, b, c = [pose["DEF-" + part + ".L"].head for part in ("thigh", "shin", "foot")]
    bend = math.degrees((b-a).angle(c-b))
    assert 60. < bend < 70., bend
    pose["thigh_parent.L"]["IK_FK"] = 1.
    assert "重选" in panel(rig)[2] and not panel(rig)[3][foot.name]
    assert not rig.animation_data.action
    bpy.ops.object.mode_set(mode='OBJECT')
    assert not pick.poll()
    print("Pose shortcuts passed. Left IK foot Z +0.2, knee flexion %.2f degrees." % bend)


bpy.ops.wm.open_mainfile(filepath=str(ROOT / "MMD实测" / "绑定结果" / "桑多涅.blend"),
                         load_ui=False, use_scripts=False)
for cls in tools['CLASSES']:
    bpy.utils.register_class(cls)
try:
    view = next(a for a in CTX.screen.areas if a.type == 'VIEW_3D')
    sidebar = next(r for r in view.regions if r.type == 'UI')
    with CTX.temp_override(area=view, region=sidebar):
        exercise(bpy.data.objects["CF_Rig"])
finally:
    for cls in reversed(tools['CLASSES']):
        bpy.utils.unregister_class(cls)
