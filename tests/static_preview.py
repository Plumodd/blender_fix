"""Small, same-camera views of a local fixture. Never save or edit the input."""
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, PRIVATE, array


def world(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mat = np.array(ev.matrix_world)
    return array(ev.data.vertices, 'co', 3) @ mat[:3, :3].T + mat[:3, 3]


def capture():
    assert bpy.app.background and not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.open_mainfile(filepath=str(DATA / '静态服装/桑多涅.blend'), load_ui=False, use_scripts=False)
    ctx = bpy.context
    sc = ctx.scene
    rig = sc.objects["CF_Rig"]
    body, fabric = rig['cf_body'], rig['cf_cloth_0']
    base = world(fabric)
    camera = bpy.data.objects.new('CF view', bpy.data.cameras.new('Cloth check'))
    sc.collection.objects.link(camera)
    sc.camera = camera
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 2.26
    camera.location = (3.25, -5., 1.36)
    camera.rotation_euler = (Vector((0., 0., 1.04)) - camera.location).to_track_quat('-Z', 'Y').to_euler()
    sc.world = bpy.data.worlds.new('Blue grey')
    sc.world.color = (.042, .056, .083)
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
    sc.eevee.taa_render_samples = 8
    sc.view_settings.view_transform = 'Standard'
    sc.render.resolution_x, sc.render.resolution_y = 700, 896
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    folder = PRIVATE / "stationary/views"
    folder.mkdir(parents=True, exist_ok=True)
    for tag, lift, isolate in (("rest", 0., False), ("lift", .20, False), ("cloth", .20, True)):
        rig.pose.bones["foot_ik.L"].location.z = lift
        body.hide_render = isolate
        rig.update_tag()
        ctx.view_layer.update()
        assert np.array_equal(world(fabric), base)
        sc.render.filepath = str(folder / (tag + '.png'))
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    capture()
