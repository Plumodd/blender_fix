"""Static local inspection of the actual deformed meshes saved by mmd_acceptance."""
from pathlib import Path
import math
import sys
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE

assert bpy.app.background
bpy.ops.wm.read_factory_settings(use_empty=True)
ctx = bpy.context
sc = ctx.scene
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Cam"))
sc.collection.objects.link(cam)
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 5.24
cam.location = (0, -5, 1.075)
cam.rotation_euler = (math.pi / 2, 0, 0)
sc.camera = cam
sc.render.engine = 'BLENDER_EEVEE_NEXT'
sc.eevee.taa_render_samples = 8
world = bpy.data.worlds.new('Slate')
world.color = (.046, .056, .080)
sc.world = world
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x = 1580
sc.render.resolution_y = 735
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'
rest = '--rest' in sys.argv
for i, name in enumerate(MODELS):
    path = DATA / "绑定结果" / (name + ".blend")
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.collections = [k for k in src.collections if k.startswith("CF · ")]
    group, = dst.collections
    sc.collection.children.link(group)
    rig, = [o for o in group.all_objects if o.get("cf_version")]
    body = rig['cf_body']
    rig.location.x = (i - 1) * 1.73
    ctx.view_layer.update()
    if not rest:
        pose = rig.pose.bones
        for side, sign, rise, bend, twist in (
                (".L", 1, (29, 8, -23), (23, 40, 11), (-12, -20, 0)),
                (".R", -1, (-11, 22, 12), (18, 26, 72), (8, 12, 56))):
            pose["upper_arm_parent" + side]["IK_FK"] = 1.
            rig.update_tag()
            ctx.view_layer.update()
            arm = pose["upper_arm_fk" + side]
            swing = Matrix.Rotation(math.radians(-sign * rise[i]), 4, 'Y')
            base = Matrix.Translation(arm.head)
            arm.matrix = (base @ swing @ base.inverted() @ arm.matrix
                          @ Matrix.Rotation(math.radians(twist[i]), 4, 'Y'))
            pose["forearm_fk" + side].matrix_basis = Matrix.Rotation(math.radians(bend[i]), 4, 'X')
        for control, shift in (("foot_ik.L", ((.125, -.08, .015), (.04, .120, .155), (.18, -.045, .025))[i]),):
            bone = pose[control]
            mat = bone.matrix.copy()
            mat.translation += Vector(shift)
            bone.matrix = mat
        for digit in ("pinky", "ring", "middle", "index"):
            for section in (1, 2, 3):
                pose[f"CF-{digit}.{section:02}.L"].rotation_euler.x = (.18, .28, .3)[i]
        pose["CF-face"]["smile"] = (.36, .55, .9)[i]
        if i == 2:
            pose["CF-face"]["blink.R"] = .96
        pose["head"].matrix = pose["head"].matrix @ Matrix.Rotation((.105, -.115, -.18)[i], 4, 'Y')
        rig.update_tag()
        ctx.view_layer.update()
    print(name, len(body.data.vertices), body.matrix_world.translation, flush=True)
    # Match an unlit diffuse preview. Materials only change in this
    # temporary scene and are never written back to the linked source files.
    for m in body.data.materials:
        if not m or not m.use_nodes:
            continue
        bs = next(t for t in m.node_tree.nodes if t.type == 'BSDF_PRINCIPLED')
        if bs.inputs['Base Color'].links:
            m.node_tree.links.new(bs.inputs['Base Color'].links[0].from_socket,
                                  bs.inputs['Emission Color'])
        else:
            bs.inputs['Emission Color'].default_value = bs.inputs['Base Color'].default_value
        bs.inputs['Emission Strength'].default_value = .91
        bs.inputs['Specular IOR Level'].default_value = .04
        if m.surface_render_method == 'BLENDED':
            m.use_transparency_overlap = False
sc.render.filepath = str(PRIVATE / ('rest.png' if rest else 'posed.png'))
bpy.ops.render.render(write_still=True)
