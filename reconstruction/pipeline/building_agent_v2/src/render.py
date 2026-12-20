"""Blender 5.2 CPU review renderer, executed inside the job sandbox.

blender -b -t 3 --factory-startup -Y --python-exit-code 11 -P src/render.py -- \
    INPUT_DIR MODEL_BLEND OUTPUT_DIR VIEW MODE

VIEW is an evidence frame name, orbit:azimuth:elevation (degrees from +X
toward +Y, above XY), or detail:object-name. MODE is textured, clay or mask.
The asset's coordinates and camera poses are local metres. This script never
loads reference photos, edits the saved .blend, or uses its background.
"""
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector


LONG_SIDE = 900
# OpenCV (+x right, +y down, +z forward) to Blender camera axes.
FLIP = Matrix.Diagonal((1.0, -1.0, -1.0))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def frame_camera(view):
    """Map the half-open crop in full-frame pixel coordinates to the PNG."""
    w, h = view["width"], view["height"]
    crop = view.get("crop")
    if crop is None:
        crop = [0, 0, w, h]
    x0, y0, x1, y1 = crop
    require(all(type(v) is int for v in (w, h, *crop))
            and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, "invalid crop")
    cw, ch = x1 - x0, y1 - y0
    ratio = min(1., LONG_SIDE / max(cw, ch))
    width, height = round(cw * ratio), round(ch * ratio)
    require(min(width, height) >= 4, "crop too small for Blender")
    sx, sy = width / cw, height / ch
    (fx, skew, cx), (other, fy, cy), row = view["K"]
    require(skew == other == 0 and list(row) == [0, 0, 1]
            and fx > 0 and fy > 0, "expected PINHOLE intrinsics")
    # The calibrated frame and Blender both put pixel centres at i+0.5.
    # After resizing by each rounded extent no extra half-pixel shift is needed.
    K = [[fx * sx, 0, (cx - x0) * sx], [0, fy * sy, (cy - y0) * sy], [0, 0, 1]]
    return dict(width=width, height=height, crop=crop, scale=[sx, sy],
                K=K, R=view["R"], t=view["t"], full_size=[w, h])


def inspection_camera(asset, view, scene):
    """Frame the original bounding sphere consistently across candidates."""
    low, high = map(Vector, asset["bounds"])
    centre = (low + high) / 2
    radius = (high - low).length / 2
    if view.startswith("orbit:"):
        _, az, el = view.split(":")
        a, e = math.radians(float(az)), math.radians(float(el))
        require(-math.pi/2 <= e <= math.pi/2, "invalid orbit elevation")
    else:
        obj = scene.objects.get(view[len("detail:"):])
        require(obj is not None, "unknown detail object")
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        corners = [evaluated.matrix_world @ Vector(c) for c in evaluated.bound_box]
        point = sum(corners, Vector()) / len(corners)
        radius = max((p - point).length for p in corners)
        offset = point - centre
        a = math.atan2(offset.y, offset.x)
        e = math.radians(75 if offset.xy.length < offset.z else 12)
        centre = point
    require(radius > 0, "empty inspection bounds")
    width, height = LONG_SIDE, round(LONG_SIDE * .75)
    f = width * 1.25
    # Sphere fits the smaller screen dimension with a margin on both sides.
    distance = radius * math.hypot(1., f / (.445 * height))
    right = Vector((-math.sin(a), math.cos(a), 0))
    forward = Vector((-math.cos(a) * math.cos(e), -math.sin(a) * math.cos(e), -math.sin(e)))
    R = Matrix((right, forward.cross(right), forward))
    t = -(R @ (centre - distance * forward))
    return dict(width=width, height=height, crop=None, scale=[1, 1],
                K=[[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]],
                R=[list(row) for row in R], t=list(t), full_size=None)


def set_camera(scene, spec):
    width, height = spec["width"], spec["height"]
    (fx, _, cx), (_, fy, cy), _ = spec["K"]
    R, t = Matrix(spec["R"]), Vector(spec["t"])
    require(len(R) == len(R[0]) == len(t) == 3 and abs(R.determinant() - 1) < 1e-4
            and max(abs(u - v) for row, ref in zip(R @ R.transposed(), Matrix.Identity(3))
                    for u, v in zip(row, ref)) < 1e-4, "invalid camera pose")
    render = scene.render
    render.resolution_percentage = 100
    render.resolution_x, render.resolution_y = width, height
    # Fixed horizontal sensor fit also handles off-centre portrait crops.
    aspect = fx / fy
    render.pixel_aspect_x = max(1., 1. / aspect)
    render.pixel_aspect_y = max(1., aspect)
    camera = bpy.data.cameras.new("ReviewCamera")
    camera.sensor_fit = "HORIZONTAL"
    camera.sensor_width = 36.
    camera.lens = fx * camera.sensor_width / width
    camera.shift_x = (width / 2 - cx) / width
    camera.shift_y = (cy - height / 2) * aspect / width
    camera.clip_start, camera.clip_end = .001, 10000.
    obj = bpy.data.objects.new("ReviewCamera", camera)
    scene.collection.objects.link(obj)
    obj.matrix_world = (R.transposed() @ FLIP).to_4x4()
    obj.location = -(R.transposed() @ t)
    scene.camera = obj
    # Blender silently clamps out-of-range settings. Never return a shifted view.
    actual = (render.resolution_x, render.resolution_y,
              camera.lens * width / camera.sensor_width,
              render.pixel_aspect_y / render.pixel_aspect_x,
              width / 2 - width * camera.shift_x,
              height / 2 + width * camera.shift_y / aspect)
    require(all(math.isclose(x, y, abs_tol=.001, rel_tol=1.e-6)
                for x, y in zip(actual, (width, height, fx, aspect, cx, cy))),
            "intrinsics outside Blender camera limits")


def configure(scene, mode):
    mask = mode == "mask"
    render = scene.render
    render.engine = "CYCLES"
    render.threads_mode, render.threads = "FIXED", 3
    render.use_compositing = render.use_sequencer = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    render.dither_intensity = 0.
    cycles = scene.cycles
    cycles.device, cycles.seed = "CPU", 0
    cycles.samples = {"mask": 1, "clay": 4, "textured": 8}[mode]
    cycles.use_adaptive_sampling = False
    cycles.max_bounces = 0 if mask else 3
    cycles.use_denoising = not mask
    if mask:
        scene.view_settings.view_transform = "Standard"
        cycles.pixel_filter_type = "BOX"
    else:
        cycles.denoiser = "OPENIMAGEDENOISE"
        cycles.denoising_use_gpu = False

    world = scene.world = bpy.data.worlds.new("ReviewWorld")
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.76, .84, 1., 1.)
    background.inputs["Strength"].default_value = 0 if mask else .82
    if not mask:
        # Use a darker, flat camera background so neutral clay silhouettes
        # stay legible without dimming the illumination on the model.
        tree = world.node_tree
        paths = tree.nodes.new("ShaderNodeLightPath")
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = background.inputs["Color"].default_value
        mix.inputs[2].default_value = (.125, .20, .30, 1.)
        tree.links.new(paths.outputs["Is Camera Ray"], mix.inputs[0])
        tree.links.new(mix.outputs[0], background.inputs["Color"])
        sun = bpy.data.lights.new("ReviewSun", "SUN")
        sun.energy, sun.angle = 2.45, math.radians(6)
        lamp = bpy.data.objects.new("ReviewSun", sun)
        scene.collection.objects.link(lamp)
        lamp.rotation_euler = Vector((.55, .44, -1.)).to_track_quat("-Z", "Y").to_euler()
    if mode != "textured":
        material = bpy.data.materials.new("ReviewOverride")
        tree = material.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeEmission" if mask else "ShaderNodeBsdfDiffuse")
        shader.inputs["Color"].default_value = (1., 1., 1., 1.) if mask else (.63, .60, .55, 1.)
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(shader.outputs[0], output.inputs["Surface"])
        scene.view_layers[0].material_override = material


def build_review_scene():
    # Isolate the model from any scene compositor, sequencer, cameras, lighting,
    # world textures or colour-management settings saved by the author.
    src = bpy.context.scene
    scene = bpy.data.scenes.new("Review")
    pending = [bpy.context.view_layer.layer_collection]
    seen = set()
    while pending:
        layer = pending.pop()
        if layer.exclude or layer.collection.hide_render:
            continue
        pending.extend(layer.children)
        for obj in layer.collection.objects:
            if obj in seen or obj.hide_render:
                continue
            if obj.type in {"MESH", "CURVE", "SURFACE", "FONT"}:
                seen.add(obj)
                scene.collection.objects.link(obj)
    require(len(scene.objects), "no renderable objects in model")
    scene.frame_set(src.frame_current)
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    return scene


def main(input_dir, model, output_dir, view, mode):
    require(mode in {"mask", "textured", "clay"}, "invalid review mode")
    asset = json.loads((Path(input_dir) / "asset.json").read_bytes())
    result = bpy.ops.wm.open_mainfile(filepath=str(Path(model).resolve()),
                                      load_ui=False, use_scripts=False)
    require("FINISHED" in result, "could not open candidate")
    scene = build_review_scene()
    if view.startswith(("orbit:", "detail:")):
        spec = inspection_camera(asset, view, scene)
    else:
        matches = [v for v in asset["views"] if v["name"] == view]
        require(len(matches) == 1, "unknown or duplicate evidence frame")
        spec = frame_camera(matches[0])
    spec.update(target=asset["target"], mode=mode, view=view)
    info = json.dumps(spec, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    configure(scene, mode)
    set_camera(scene, spec)
    out = Path(output_dir).absolute()
    require(not out.is_symlink() and out.resolve() != Path(input_dir).resolve(),
            "separate review output directory required")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        image = Path(scratch) / "render.png"
        meta = image.with_suffix(".json")
        scene.render.filepath = str(image)
        result = bpy.ops.render.render(write_still=True, scene=scene.name)
        require("FINISHED" in result and image.is_file(), "review render failed")
        meta.write_text(info, encoding="utf-8")
        image.replace(out / image.name)
        meta.replace(out / meta.name)


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
