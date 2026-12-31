"""Blender -b --factory-startup --disable-autoexec -t 1 --python-exit-code 1 -P tests/garment_marks.py"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np


assert (bpy.app.background and "--factory-startup" in sys.argv and "--disable-autoexec" in sys.argv
        and not bpy.data.filepath), "Run in a fresh factory background session."
sys.dont_write_bytecode = True
path = Path(__file__).resolve().parents[1] / "character_fit" / "garment_marks.py"
spec = spec_from_file_location("cf_garment_test", path)
marks = module_from_spec(spec)
spec.loader.exec_module(marks)
CTX = bpy.context
TAG = marks.ATTRIBUTE
AUTO = np.array([False, True, False, True])


def make_object(name, mesh=None):
    if mesh is None:
        mesh = bpy.data.meshes.new(name)
        verts = [(x + dx, y, 0) for x in range(0, 8, 2) for dx, y in ((0, 0), (1, 0), (0, 1))]
        mesh.from_pydata(verts, [], [(i, i+1, i+2) for i in range(0, 12, 3)])
        mesh.attributes.new("Artist", 'INT', 'FACE').data.foreach_set("value", [4, 3, 2, 1])
        mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    CTX.collection.objects.link(obj)
    return obj


def edit(obj, *others):
    bpy.ops.object.select_all(action='DESELECT')
    for target in (obj, *others):
        target.select_set(True)
    CTX.view_layer.objects.active = obj
    assert bpy.ops.object.mode_set(mode='EDIT') == {'FINISHED'}
    bpy.ops.mesh.select_mode(type='FACE')


def select(*indices):
    mesh = CTX.active_object.data
    bm = bmesh.from_edit_mesh(mesh)
    for i, face in enumerate(bm.faces):
        face.select_set(i in indices)
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)


def check(expected):
    obj = CTX.active_object
    auto = AUTO.copy()
    auto.flags.writeable = False
    result = marks.override(obj, auto)
    assert result.dtype == np.bool_ and result.shape == auto.shape
    assert not np.shares_memory(result, auto)
    assert np.array_equal(result, expected), result
    assert np.array_equal(marks.override(obj.data, auto), result)


def invoke(action, success=True):
    status = bpy.ops.character_fit.garment_mark(action=action)
    assert status == ({'FINISHED'} if success else {'CANCELLED'}), (action, status)


def check_buttons(expected=None):
    buttons = []

    def operator(identifier, text):
        assert identifier == "character_fit.garment_mark"
        buttons.append(SimpleNamespace(text=text))
        return buttons[-1]

    row = SimpleNamespace(operator=operator)
    layout = SimpleNamespace(label=lambda **kwargs: None, row=lambda **kwargs: row)
    marks.draw(layout, CTX)
    if expected is None:
        assert not buttons
    else:
        assert row.enabled == expected
        assert [item.action for item in buttons] == ['STATIC', 'BODY', 'AUTO']


def basic():
    obj = make_object("Source")
    CTX.view_layer.objects.active = obj
    obj.select_set(True)
    obj.shape_key_add(name="Basis")
    obj.shape_key_add(name="Artist").data[1].co.z = .25
    obj.active_shape_key_index = 0
    uv = obj.data.uv_layers.new(name="UV")
    uv.data[0].uv = (.25, .75)
    assert 'UNDO' in marks.CF_OT_garment_mark.bl_options
    assert not bpy.ops.character_fit.garment_mark.poll()
    check_buttons()
    check(AUTO)
    assert TAG not in obj.data.attributes
    for bad in (np.zeros(3), np.zeros((4, 1))):
        try:
            marks.override(obj, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched mask was accepted")
    edit(obj)
    select()
    check_buttons(False)
    invoke('STATIC', False)
    select(0, 2)
    check_buttons(True)
    assert bpy.ops.character_fit.garment_mark() == {'CANCELLED'}
    invoke('AUTO', False)
    assert TAG not in obj.data.attributes

    # Background Python lacks UI event boundaries. Use real edit-mode undo snapshots.
    assert bpy.ops.ed.undo_push(message="Before marking") == {'FINISHED'}
    invoke('STATIC')
    assert bpy.ops.ed.undo_push(message="After marking") == {'FINISHED'}
    check([True, True, True, True])
    assert bpy.ops.ed.undo() == {'FINISHED'}
    assert TAG not in CTX.active_object.data.attributes
    check(AUTO)
    assert bpy.ops.ed.redo() == {'FINISHED'}
    check([True, True, True, True])

    select(1, 2)
    invoke('BODY')
    check([True, False, False, True])
    bpy.ops.object.mode_set(mode='OBJECT')
    obj = CTX.active_object
    layer = obj.data.attributes[TAG]
    assert (layer.domain, layer.data_type) == ('FACE', 'INT')
    assert [e.value for e in layer.data] == [1, -1, -1, 0]
    check_buttons()
    check([True, False, False, True])
    edit(obj)
    select(0, 1)
    invoke('AUTO')
    assert TAG in obj.data.attributes
    select(2)
    invoke('AUTO')
    assert TAG not in obj.data.attributes
    bpy.ops.object.mode_set(mode='OBJECT')
    check(AUTO)
    assert TAG not in obj.data.attributes
    assert [e.value for e in obj.data.attributes["Artist"].data] == [4, 3, 2, 1]
    assert len(obj.data.vertices) == 12 and len(obj.data.polygons) == 4
    assert obj.data.shape_keys.key_blocks["Artist"].data[1].co.z == .25
    assert tuple(obj.data.uv_layers["UV"].data[0].uv) == (.25, .75)


def conflicts():
    obj = make_object("Zero")
    obj.data.attributes.new(TAG, 'INT', 'FACE')
    CTX.view_layer.objects.active = obj
    check_buttons()
    check(AUTO)
    assert TAG in obj.data.attributes  # reads and UI never clean up source data
    edit(obj)
    select(1)
    invoke('AUTO')
    bpy.ops.object.mode_set(mode='OBJECT')
    assert TAG not in obj.data.attributes
    for kind, domain, value in (('FLOAT', 'FACE', .25), ('INT', 'POINT', 1), ('INT', 'FACE', 7)):
        obj = make_object("Conflict")
        attr = obj.data.attributes.new(TAG, kind, domain)
        attr.data[0].value = value
        original = [e.value for e in attr.data]
        edit(obj)
        select(0, 1, 2, 3)
        for action in ('STATIC', 'BODY', 'AUTO'):
            invoke(action, False)
        check(AUTO)
        bpy.ops.object.mode_set(mode='OBJECT')
        check(AUTO)
        attr = obj.data.attributes[TAG]
        assert (attr.data_type, attr.domain) == (kind, domain)
        assert [e.value for e in attr.data] == original
        assert not any(a.name.startswith(TAG + ".") for a in obj.data.attributes)


def isolation():
    obj, other = make_object("Active"), make_object("Other")
    edit(obj, other)
    assert len(CTX.objects_in_mode) == 2
    bpy.ops.mesh.select_all(action='SELECT')
    invoke('STATIC')
    assert TAG in obj.data.attributes and TAG not in other.data.attributes
    bpy.ops.object.mode_set(mode='OBJECT')
    make_object("Shared", other.data)
    edit(other)
    select(1)
    invoke('BODY', False)
    assert TAG not in other.data.attributes
    bpy.ops.object.mode_set(mode='OBJECT')
    result = make_object("Generated")
    result["cf_result"] = True
    edit(result)
    select(0)
    invoke('STATIC', False)
    assert TAG not in result.data.attributes
    bpy.ops.object.mode_set(mode='OBJECT')


for cls in marks.CLASSES:
    bpy.utils.register_class(cls)
try:
    basic()
    conflicts()
    isolation()
finally:
    for cls in reversed(marks.CLASSES):
        bpy.utils.unregister_class(cls)
print("Garment marks passed: edit, merge, undo/redo, cleanup, conflict safety and isolation.")
