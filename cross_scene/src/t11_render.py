#!/usr/bin/env python3
"""Top-down workbench render of the coarse scene (T12 evidence view)."""
import sys
from pathlib import Path

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"


def main(site):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(PIPE / f"runs/{site}/t11_{site}_coarse.blend"))
    scene = bpy.context.scene
    frz = __import__("json").loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(x1 - x0, y1 - y0)
    cam_data = bpy.data.cameras.new("top")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = span * 1.15
    cam = bpy.data.objects.new("top", cam_data)
    cam.location = (cx - x0, cy - y0, 120.0)
    cam.rotation_euler = (0, 0, 0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.film_transparent = False
    try:
        scene.render.image_settings.view_transform = "Standard"
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    # kill ambient world light so emission colors render pure
    if scene.world is None:
        scene.world = bpy.data.worlds.new("black")
    scene.world.use_nodes = False
    scene.world.color = (0.0, 0.0, 0.0)
    try:
        scene.world.light_settings.use_ambient_occlusion = False
    except Exception:
        pass
    for i in range(8):
        try:
            setattr(scene.eevee, f"use_raytracing", False)
        except Exception:
            pass
        break
    try:
        scene.eevee.use_raytracing = False
        scene.eevee.use_shadows = False
        scene.eevee.use_shadow_high_bitdepth = False
        scene.eevee.use_bloom = False if hasattr(scene.eevee, "use_bloom") else False
    except Exception:
        pass
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    out = PIPE / f"runs/{site}/t12_render_top.png"
    scene.render.filepath = str(out)
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print("rendered", out)
    # second pass: hide inferred/placeholder layers (T12 completeness view)
    for c in bpy.data.collections:
        if "Inferred" in c.name or "Placeholder" in c.name:
            c.hide_viewport = True
            c.hide_render = True
    out2 = PIPE / f"runs/{site}/t12_render_clean.png"
    scene.render.filepath = str(out2)
    bpy.ops.render.render(write_still=True)
    print("rendered", out2)


if __name__ == "__main__":
    main(sys.argv[-1])
