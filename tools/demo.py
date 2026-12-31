"""Build the local pose test from a separate CC0 Blender Studio character."""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import character_fit as cf


def test_action(rig, scene):
    pose = rig.pose.bones
    face = pose["CF-face"]
    hand = pose["hand_ik.L"]
    gaze = pose["CF-gaze"]
    neutral = hand.matrix.copy()
    for frame, reach, smile in ((1, 0., 0.), (14, .25, .12), (35, 1., .78),
                                 (47, .94, .85), (62, .14, .35), (73, 0., 0.)):
        goal = neutral.copy()
        goal.translation += Vector((.035, -.19, .115)) * reach
        hand.matrix = goal
        hand.keyframe_insert("location", frame=frame, group=hand.name)
        gaze.location.x = -.075 * reach
        gaze.keyframe_insert("location", frame=frame, group=gaze.name)
        face["smile"] = smile
        face.keyframe_insert('["smile"]', frame=frame, group=face.name)
        face["jaw_open"] = .12 * smile
        face.keyframe_insert('["jaw_open"]', frame=frame, group=face.name)
    for frame, factor in ((1, 0.), (11, 0.), (14, 1.), (18, 0.), (50, 0.), (53, 1.), (57, 0.), (73, 0.)):
        for key in ("blink.L", "blink.R"):
            face[key] = factor
            face.keyframe_insert(f'["{key}"]', frame=frame, group=face.name)
    rig.animation_data.action.name = "CF · IK 与表情测试"
    scene.frame_start, scene.frame_end = 1, 72
    scene.render.fps = 24
    for frame, name in ((1, "Neutral"), (14, "Blink"), (35, "Hand IK"), (47, "Smile")):
        scene.timeline_markers.new(name, frame=frame)
    scene.frame_set(1)


def main():
    assert bpy.app.background
    bpy.ops.wm.open_mainfile(filepath=str(root / "work/external/studio_A.blend"), use_scripts=False)
    cf.register()
    ctx = bpy.context
    ctx.preferences.filepaths.save_version = 0
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    rig = ctx.active_object
    body = rig["cf_body"]
    # The add-on supplies its own pose panel. The demo needs no auto-run code.
    for text in bpy.data.texts:
        if text.name == rig.name + "_ui.py":
            text.use_module = False
    assert rig["cf_intersections"] == 0
    assert len(body.data.uv_layers) == 1
    test_action(rig, ctx.scene)
    polys = np.array([p.vertices[:] for p in body.data.polygons])
    for frame in (1, 14, 35, 47, 53):
        ctx.scene.frame_set(frame)
        coords = cf.pipeline._points(body.evaluated_get(ctx.evaluated_depsgraph_get()))
        count = len(cf.pipeline.fitting.intersections(coords, polys))
        print("Frame", frame, "pairs", count, "fingertip", coords[10500])
    ctx.scene.frame_set(1)
    for area in ctx.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        space = area.spaces.active
        space.show_region_ui = True
        space.overlay.show_floor = False
        space.overlay.show_axis_x = False
        space.overlay.show_axis_y = False
        space.overlay.show_cursor = False
        space.overlay.show_relationship_lines = False
        space.shading.color_type = 'MATERIAL'
        space.shading.show_cavity = True
        space.shading.cavity_type = 'WORLD'
        space.region_3d.view_distance = 2.65
        space.region_3d.view_location = (.38, 0., .9)
    assert bpy.ops.character_fit.pose() == {'FINISHED'}
    bpy.ops.pose.select_all(action='DESELECT')
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "dist/CharacterFit-Demo.blend"), compress=True)


if __name__ == "__main__":
    main()
