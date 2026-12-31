"""blender -b --factory-startup work/external/studio_T.blend --python-exit-code 1 -P tests/guide_check.py"""

from pathlib import Path
import sys
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import character_fit as cf


def snapshot():
    return {key: {(item.as_pointer(), item.name) for item in getattr(bpy.data, key)}
            for key in ("objects", "collections", "meshes", "armatures",
                        "materials", "texts", "shape_keys")}


def cancelled(message=None):
    try:
        result = bpy.ops.character_fit.build(manual=True)
    except RuntimeError as error:
        if message:
            assert message in str(error), str(error)
        print("Expected cancellation:", error)
    else:
        assert result == {'CANCELLED'}, result


cf.register()
ctx = bpy.context
settings = ctx.scene.cf_settings
source = ctx.active_object
assert source and source.type == 'MESH', "Open studio_T.blend first"
settings.iterations = 2
expected = snapshot()
cancelled()
assert snapshot() == expected
assert bpy.ops.character_fit.guides() == {'FINISHED'}
assert bpy.ops.character_fit.guides() == {'CANCELLED'}
collection = settings.guides
assert len(collection.objects) == 25
assert collection["cf_source"] == source
assert all(x.type == 'EMPTY' and x.hide_render for x in collection.objects)
marker = collection.objects[0]
collection.objects.unlink(marker)
before = snapshot()
cancelled()
assert settings.guides == collection and snapshot() == before
collection.objects.link(marker)
duplicate = marker.copy()
collection.objects.link(duplicate)
before = snapshot()
cancelled()
assert settings.guides == collection and snapshot() == before
assert len(collection.objects) == 26
assert bpy.ops.character_fit.guides(clear=True) == {'FINISHED'}
assert not settings.guides and snapshot() == expected

# Rebuild after clearing. Change one guide with the body deselected, as in the UI.
ctx.view_layer.objects.active = source
assert bpy.ops.character_fit.guides() == {'FINISHED'}
collection = settings.guides
guides = {o["cf_key"]: o for o in collection.objects}
assert set(guides) == set(cf.pipeline.KEYS)
wrist = guides["wrist.L"]
wrist.location.x += .009
wrist.select_set(True)
ctx.view_layer.objects.active = wrist
ctx.view_layer.update()
target = wrist.matrix_world.translation.copy()
assert not source.select_get()
before = snapshot()
visibility = (source.hide_get(), source.hide_render)
show = cf.pipeline.set_result_visible
problems = []


def late_failure(rig, visible):
    show(rig, visible)
    raise RuntimeError("Injected after hiding source")


# Fail after real fitting, Rigify and binding, before clearing calibration.
with patch.object(cf.pipeline, 'set_result_visible', late_failure):
    cancelled("Injected after hiding source")
ctx.view_layer.update()
after = snapshot()
for key in before:
    if before[key] != after[key]:
        problems.append((key, after[key] ^ before[key]))
assert settings.guides == collection and len(collection.objects) == 25
assert not settings.last_rig
assert (wrist.location - target).length < 1e-6
assert ctx.active_object == wrist and set(ctx.selected_objects) == {wrist}
if (source.hide_get(), source.hide_render) != visibility:
    problems.append(("Source visibility changed", visibility, source.hide_get(), source.hide_render))
print("Rollback issues:", problems, flush=True)

# Without undo or a reload, rerun with the same edited markers.
assert bpy.ops.character_fit.build(manual=True) == {'FINISHED'}
ctx.view_layer.update()
rig = settings.last_rig
assert rig and rig == ctx.active_object
assert not settings.guides
assert not any(o.get("cf_key") for o in bpy.data.objects)
actual = rig.matrix_world @ rig.data.bones["DEF-hand.L"].head_local
assert (actual - target).length < .0001, (actual, target)
assert source.hide_get() and source.hide_render
assert bpy.ops.character_fit.show() == {'FINISHED'}
assert (source.hide_get(), source.hide_render) == visibility, problems
assert bpy.ops.character_fit.show() == {'FINISHED'}
assert source.hide_get() and source.hide_render
assert not problems, problems
cf.unregister()
print("GUIDE CHECK PASSED")
