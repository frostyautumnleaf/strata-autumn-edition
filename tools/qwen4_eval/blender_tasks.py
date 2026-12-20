"""Blender (bpy) tasks with executable checks.  Each task: id, prompt, check(bpy) -> raises AssertionError when the scene is wrong.
The candidate script runs first (in a fresh empty scene, headless), then the check reads bpy.data."""
import math

PRE = "Write a Blender Python (bpy) script, for Blender 4.x run headless as `blender -b --python script.py`, that "
POST = " Start from an empty scene (the script must not rely on the default cube, camera or light existing). Reply with the script in one code block and nothing else."

def objs(bpy, kind=None):
    return [o for o in bpy.data.objects if kind is None or o.type == kind]

def one(bpy, name):
    o = bpy.data.objects.get(name)
    assert o is not None, f"no object named {name}"
    return o

def close(a, b, tol=1e-2):
    return abs(a - b) <= tol

def dims(o, want, tol=2e-2):
    for a, b in zip(o.dimensions, want):
        assert close(a, b, tol), f"dimensions {tuple(round(x, 3) for x in o.dimensions)} != {want}"

def loc(o, want, tol=2e-2):
    for a, b in zip(o.matrix_world.translation, want):
        assert close(a, b, tol), f"location {tuple(round(x, 3) for x in o.matrix_world.translation)} != {want}"

T = []
def task(id, text):
    def deco(f):
        T.append({"id": id, "prompt": PRE + text + POST, "check": f})
        return f
    return deco

@task("cube_box", "creates a cube named \"Box\" that is 2 m wide, 2 m deep and 2 m tall, with its centre at (0, 0, 1).")
def _(bpy):
    o = one(bpy, "Box"); dims(o, (2, 2, 2)); loc(o, (0, 0, 1))

@task("uv_sphere", "creates a UV sphere named \"Ball\" with radius 1.5, 32 segments and 16 rings, with smooth shading on all faces.")
def _(bpy):
    o = one(bpy, "Ball"); assert o.type == "MESH"; assert len(o.data.vertices) == 482, len(o.data.vertices); dims(o, (3, 3, 3))
    assert all(p.use_smooth for p in o.data.polygons), "not smooth"

@task("cube_grid", "creates a 5 by 5 grid of cubes, each 0.5 m wide, spaced 1.5 m apart (centre to centre) on the X and Y axes, centred on the world origin, all at z = 0.25.")
def _(bpy):
    m = objs(bpy, "MESH"); assert len(m) == 25, len(m)
    xs = sorted({round(o.matrix_world.translation.x, 2) for o in m}); ys = sorted({round(o.matrix_world.translation.y, 2) for o in m})
    assert xs == [-3.0, -1.5, 0.0, 1.5, 3.0] and ys == xs, (xs, ys)
    for o in m: dims(o, (0.5, 0.5, 0.5)); assert close(o.matrix_world.translation.z, 0.25)

@task("pillar", "creates an octagonal prism named \"Pillar\" (a cylinder with 8 vertices per cap) with radius 1 and a height of 3, standing on the XY plane (its bottom at z = 0).")
def _(bpy):
    o = one(bpy, "Pillar"); assert len(o.data.vertices) == 16, len(o.data.vertices)
    zs = [(o.matrix_world @ v.co).z for v in o.data.vertices]; assert close(min(zs), 0) and close(max(zs), 3), (min(zs), max(zs))

@task("camera_light", "adds a camera named \"Cam\" at (7, -7, 5) that points at the world origin, and a sun light named \"Sun\" with energy 3. The camera must be the scene's active camera.")
def _(bpy):
    c = one(bpy, "Cam"); assert c.type == "CAMERA"; s = one(bpy, "Sun"); assert s.type == "LIGHT" and s.data.type == "SUN" and close(s.data.energy, 3)
    assert bpy.context.scene.camera == c, "not the active camera"
    from mathutils import Vector
    fwd = c.matrix_world.to_quaternion() @ Vector((0, 0, -1)); to = (Vector((0, 0, 0)) - c.matrix_world.translation).normalized()
    assert fwd.dot(to) > 0.999, f"camera does not look at the origin ({fwd.dot(to):.4f})"

@task("red_metal", "creates a cube named \"Cube\" and gives it a material named \"RedMetal\" that uses a Principled BSDF with base color (1, 0, 0, 1), metallic 1.0 and roughness 0.2.")
def _(bpy):
    o = one(bpy, "Cube"); m = bpy.data.materials.get("RedMetal"); assert m and m.use_nodes and o.active_material == m
    n = next((x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED"), None); assert n
    bc = n.inputs["Base Color"].default_value; assert close(bc[0], 1) and close(bc[1], 0) and close(bc[2], 0)
    assert close(n.inputs["Metallic"].default_value, 1) and close(n.inputs["Roughness"].default_value, 0.2)

@task("bevel_mod", "creates a cube named \"Block\" and adds a Bevel modifier to it (not applied) with width 0.1 and 3 segments, limited to edges by angle is not needed.")
def _(bpy):
    o = one(bpy, "Block"); b = [m for m in o.modifiers if m.type == "BEVEL"]; assert b, "no bevel"; assert close(b[0].width, 0.1, 1e-3) and b[0].segments == 3

@task("array_mod", "creates a cube named \"Step\" and adds an Array modifier (not applied) that makes 5 copies in total, each offset by 2 m along the X axis (use a constant offset, not a relative one).")
def _(bpy):
    o = one(bpy, "Step"); a = [m for m in o.modifiers if m.type == "ARRAY"]; assert a; a = a[0]
    assert a.count == 5 and a.use_constant_offset and not a.use_relative_offset and close(a.constant_offset_displace[0], 2)

@task("subsurf_monkey", "adds the Suzanne monkey mesh named \"Monkey\", sets smooth shading, and applies a Subdivision Surface modifier of level 2 so that the modifier no longer exists but the geometry is subdivided.")
def _(bpy):
    o = one(bpy, "Monkey"); assert not o.modifiers, "modifier still there"; n = len(o.data.vertices); assert n > 1500, n

@task("pyramid_bmesh", "builds a square pyramid named \"Pyramid\" with bmesh and no bpy.ops mesh operators: a 2 m by 2 m base centred on the origin at z = 0 and an apex at (0, 0, 2); 5 vertices and 5 faces (one quad and four triangles), then links the object to the scene.")
def _(bpy):
    o = one(bpy, "Pyramid"); assert len(o.data.vertices) == 5 and len(o.data.polygons) == 5, (len(o.data.vertices), len(o.data.polygons))
    assert sorted(len(p.vertices) for p in o.data.polygons) == [3, 3, 3, 3, 4]; dims(o, (2, 2, 2))
    assert max(v.co.z for v in o.data.vertices) > 1.99

@task("torus", "creates a torus named \"Ring\" with major radius 2, minor radius 0.5, 48 major segments and 12 minor segments.")
def _(bpy):
    o = one(bpy, "Ring"); assert len(o.data.vertices) == 576, len(o.data.vertices); dims(o, (5, 5, 1))

@task("keyframes", "creates a cube named \"Mover\", keyframes its location at (0, 0, 0) on frame 1 and at (5, 0, 0) on frame 24, and sets the scene's frame range to 1 to 24.")
def _(bpy):
    o = one(bpy, "Mover"); sc = bpy.context.scene; assert sc.frame_start == 1 and sc.frame_end == 24
    fc = [f for f in o.animation_data.action.fcurves if f.data_path == "location" and f.array_index == 0] if hasattr(o.animation_data.action, "fcurves") else None
    if fc is None:
        sc.frame_set(1); a = o.location.x; sc.frame_set(24); b = o.location.x
    else:
        a = fc[0].evaluate(1); b = fc[0].evaluate(24)
    assert close(a, 0) and close(b, 5), (a, b)

@task("table", "builds a simple table out of boxes: a top 2 m by 1 m by 0.1 m whose upper face is at z = 0.8, and four legs 0.1 m by 0.1 m by 0.7 m at the four corners (the legs reach the floor at z = 0), then joins all five into a single mesh object named \"Table\" so that it is the only object in the scene.")
def _(bpy):
    m = objs(bpy); assert len(m) == 1 and m[0].name == "Table", [o.name for o in m]
    o = m[0]; dims(o, (2, 1, 0.8), 5e-2); zs = [(o.matrix_world @ v.co).z for v in o.data.vertices]; assert close(min(zs), 0, 5e-2) and close(max(zs), 0.8, 5e-2)

@task("text_mesh", "creates a 3D text object containing \"Hello\" with extrusion 0.1, then converts it to a mesh, and names the resulting object \"HelloMesh\".")
def _(bpy):
    o = one(bpy, "HelloMesh"); assert o.type == "MESH" and len(o.data.vertices) > 20; assert 0.05 < o.dimensions.z < 0.35, o.dimensions.z

@task("boolean_cut", "creates a cube of size 2 named \"Cut\" and a sphere of radius 1.2 at the same centre, applies a Boolean Difference modifier to the cube with the sphere as the operand, deletes the sphere, and ends with only the cube-with-a-hole mesh in the scene.")
def _(bpy):
    m = objs(bpy); assert len(m) == 1 and m[0].name == "Cut", [o.name for o in m]; assert not m[0].modifiers; assert len(m[0].data.vertices) > 20

@task("stairs", "creates a spiral staircase of 12 boxes named Step_01 ... Step_12; each is a box 1.5 m long (radially), 0.5 m wide and 0.1 m thick, step k (k from 0) is centred on a circle of radius 1.5 at angle 30 degrees times k around Z, raised 0.2 m times k above z = 0 (its centre at z = 0.2 times k), and rotated about Z by the same angle so that its long side points away from the axis.")
def _(bpy):
    for k in range(12):
        o = one(bpy, f"Step_{k+1:02d}"); a = math.radians(30 * k)
        loc(o, (1.5 * math.cos(a), 1.5 * math.sin(a), 0.2 * k), 5e-2)
        r = o.matrix_world.to_3x3() @ __import__("mathutils").Vector((1, 0, 0)); assert abs(r.x * math.cos(a) + r.y * math.sin(a)) > 0.98 or abs(-r.x * math.sin(a) + r.y * math.cos(a)) > 0.98
        dd = sorted(o.dimensions); assert close(dd[0], 0.1, 3e-2) and close(dd[1], 0.5, 3e-2) and close(dd[2], 1.5, 3e-2), dd

@task("render_settings", "sets the render engine to Cycles, the resolution to 1920 by 1080 at 100 percent, 64 samples, and the output file format to PNG, and sets the output path to \"/tmp/render_out\".")
def _(bpy):
    r = bpy.context.scene.render; assert r.engine == "CYCLES" and r.resolution_x == 1920 and r.resolution_y == 1080 and r.resolution_percentage == 100
    assert bpy.context.scene.cycles.samples == 64 and r.image_settings.file_format == "PNG" and r.filepath.startswith("/tmp/render_out")

@task("collection", "creates a collection named \"Props\" linked to the scene's master collection, and puts three empties named Prop_A, Prop_B and Prop_C in it (and only in it), at x = 0, 2 and 4.")
def _(bpy):
    c = bpy.data.collections.get("Props"); assert c and c.name in bpy.context.scene.collection.children
    names = sorted(o.name for o in c.objects); assert names == ["Prop_A", "Prop_B", "Prop_C"], names
    for n, x in zip("ABC", (0, 2, 4)):
        o = one(bpy, f"Prop_{n}"); assert o.type == "EMPTY" and close(o.matrix_world.translation.x, x) and o.users_collection == (c,)

@task("parenting", "creates an empty named \"Pivot\" at the origin and a cube named \"Arm\" at (2, 0, 0) that is parented to the pivot without moving it, then rotates the pivot by 90 degrees about the Z axis, so that the cube ends up at world position (0, 2, 0).")
def _(bpy):
    bpy.context.view_layer.update(); a = one(bpy, "Arm"); assert a.parent and a.parent.name == "Pivot"; loc(a, (0, 2, 0), 5e-2)

@task("circle_spheres", "places 10 spheres of radius 0.3 named Orb_0 ... Orb_9 evenly on a circle of radius 5 in the XY plane (z = 0), orb k at angle 36 degrees times k.")
def _(bpy):
    for k in range(10):
        a = math.radians(36 * k); o = one(bpy, f"Orb_{k}"); loc(o, (5 * math.cos(a), 5 * math.sin(a), 0), 3e-2); dims(o, (0.6, 0.6, 0.6), 3e-2)

@task("bmesh_extrude", "creates a cube of size 2 using bmesh only (no bpy.ops mesh operators), named \"Tower\" and centred at the origin, then extrudes its top face upward by 1 unit along +Z, so the final mesh is 2 by 2 by 3 and has 12 vertices.")
def _(bpy):
    o = one(bpy, "Tower"); assert len(o.data.vertices) == 12, len(o.data.vertices); dims(o, (2, 2, 3), 3e-2)

@task("uv_unwrap", "creates a cube named \"Unwrapped\" and gives it a UV map named \"MainUV\" produced by Smart UV Project (so every face has non-degenerate UVs).")
def _(bpy):
    o = one(bpy, "Unwrapped"); uv = o.data.uv_layers.get("MainUV"); assert uv, [u.name for u in o.data.uv_layers]
    us = [d.uv[0] for d in uv.data]; assert max(us) - min(us) > 0.3

@task("three_point", "sets up three-point lighting with three area lights named Key (energy 1000 at (4, -4, 4)), Fill (energy 300 at (-4, -3, 2)) and Rim (energy 600 at (0, 5, 4)), all pointing at the origin (use Track To constraints, or set the rotation directly).")
def _(bpy):
    from mathutils import Vector
    for n, e, p in (("Key", 1000, (4, -4, 4)), ("Fill", 300, (-4, -3, 2)), ("Rim", 600, (0, 5, 4))):
        o = one(bpy, n); assert o.type == "LIGHT" and o.data.type == "AREA" and close(o.data.energy, e, 1); loc(o, p)
        bpy.context.view_layer.update(); fwd = o.matrix_world.to_quaternion() @ Vector((0, 0, -1)); to = (-o.matrix_world.translation).normalized(); assert fwd.dot(to) > 0.995, (n, fwd.dot(to))

@task("world_color", "creates a world named \"Night\" using nodes, with a Background node of color (0.05, 0.05, 0.1, 1) and strength 1.5, and makes it the scene's world.")
def _(bpy):
    w = bpy.data.worlds.get("Night"); assert w and bpy.context.scene.world == w and w.use_nodes
    n = next((x for x in w.node_tree.nodes if x.type == "BACKGROUND"), None); assert n
    c = n.inputs["Color"].default_value; assert close(c[0], 0.05, 1e-2) and close(c[2], 0.1, 1e-2) and close(n.inputs["Strength"].default_value, 1.5)

@task("pipe_curve", "creates a Bezier circle curve object named \"Pipe\" with radius 2, round bevel depth 0.1 (so it renders as a pipe), and 4 resolution for the bevel.")
def _(bpy):
    o = one(bpy, "Pipe"); assert o.type == "CURVE" and close(o.data.bevel_depth, 0.1, 1e-3) and o.data.bevel_resolution == 4; assert o.dimensions.x > 3.9

@task("displace_plane", "creates a plane named \"Terrain\" subdivided with 64 cuts in each direction (so it has 65 by 65 vertices), size 10, and adds a Displace modifier (not applied) with a new Clouds texture named \"Hills\" and strength 1.5.")
def _(bpy):
    o = one(bpy, "Terrain"); assert len(o.data.vertices) in (65 * 65, 66 * 66), len(o.data.vertices); d = [m for m in o.modifiers if m.type == "DISPLACE"]; assert d  # 64 cuts of a 2-vertex plane = 66 per side; a 64-division grid = 65
    assert d[0].texture and d[0].texture.type == "CLOUDS" and d[0].texture.name == "Hills" and close(d[0].strength, 1.5)

@task("rigid_bodies", "sets up a rigid body scene: a plane named \"Floor\" (size 10) as a passive rigid body, and three cubes named Box_1, Box_2, Box_3 stacked above it at z = 2, 4 and 6, each an active rigid body of mass 2. The scene must have a rigid body world.")
def _(bpy):
    assert bpy.context.scene.rigidbody_world, "no rigid body world"
    f = one(bpy, "Floor"); assert f.rigid_body and f.rigid_body.type == "PASSIVE"
    for i, z in enumerate((2, 4, 6), 1):
        o = one(bpy, f"Box_{i}"); assert o.rigid_body and o.rigid_body.type == "ACTIVE" and close(o.rigid_body.mass, 2); loc(o, (0, 0, z), 5e-2)

@task("mirror_solidify", "creates a plane named \"Wing\" of size 2 moved to x = 2 (so its centre is at (2, 0, 0)), and adds a Mirror modifier mirroring across the X axis (using the world origin, i.e. no mirror object) followed by a Solidify modifier with thickness 0.2, in that order, neither applied.")
def _(bpy):
    o = one(bpy, "Wing"); t = [m.type for m in o.modifiers]; assert t == ["MIRROR", "SOLIDIFY"], t
    assert o.modifiers[0].use_axis[0] and close(o.modifiers[1].thickness, 0.2, 1e-3); loc(o, (2, 0, 0))

@task("obj_export", "creates a cube named \"Exported\" of size 2, and exports only that object to the Wavefront OBJ file \"/tmp/blender_export_test.obj\".")
def _(bpy):
    import os; p = "/tmp/blender_export_test.obj"; assert os.path.exists(p), "no file"; txt = open(p).read(); assert txt.count("\nv ") == 8 or txt.count("v ") >= 8, "vertices"; os.remove(p)

@task("vertex_group", "creates a UV sphere named \"Head\" and a vertex group named \"Top\" containing exactly the vertices whose z coordinate is greater than 0.5 (weight 1.0).")
def _(bpy):
    o = one(bpy, "Head"); g = o.vertex_groups.get("Top"); assert g
    inside = {v.index for v in o.data.vertices if any(vg.group == g.index for vg in v.groups)}; want = {v.index for v in o.data.vertices if v.co.z > 0.5}
    assert inside == want and want, (len(inside), len(want))

@task("shape_key", "creates a cube named \"Morph\" with a Basis shape key and a second shape key named \"Tall\" in which the top four vertices (z > 0) are raised by 1 unit, and sets the value of \"Tall\" to 0.5.")
def _(bpy):
    o = one(bpy, "Morph"); k = o.data.shape_keys; assert k and [b.name for b in k.key_blocks][:2] == ["Basis", "Tall"]
    t = k.key_blocks["Tall"]; assert close(t.value, 0.5, 1e-3); ups = sum(1 for a, b in zip(k.key_blocks["Basis"].data, t.data) if close(b.co.z - a.co.z, 1, 1e-3)); assert ups == 4, ups

@task("empty_driver", "creates a cube named \"Spinner\" and animates it with a driver: its Z rotation (rotation_euler[2]) is driven by the scripted expression \"frame * 0.1\".")
def _(bpy):
    o = one(bpy, "Spinner"); fc = [d for d in o.animation_data.drivers if d.data_path == "rotation_euler" and d.array_index == 2]; assert fc, "no driver"
    assert "frame" in fc[0].driver.expression and "0.1" in fc[0].driver.expression

@task("array_gear", "builds a 12-tooth gear named \"Gear\" as one mesh: a cylinder of radius 1 and depth 0.3 plus 12 box teeth (each 0.2 m radially, 0.15 m wide and 0.3 m deep) placed around the rim at 30 degree steps with their outer faces at radius 1.2, all joined into the single object \"Gear\" and no other objects in the scene.")
def _(bpy):
    m = objs(bpy); assert len(m) == 1 and m[0].name == "Gear", [o.name for o in m]; o = m[0]; dims(o, (2.4, 2.4, 0.3), 8e-2)
