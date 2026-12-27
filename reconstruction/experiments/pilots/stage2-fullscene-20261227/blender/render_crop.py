"""Render the same terrain crop and lighting from two independently saved scenes."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

destination, x, y, z, size = sys.argv[sys.argv.index("--") + 1:]
center = Vector(tuple(map(float, (x, y, z))))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 2
scene.render.resolution_x = 1040
scene.render.resolution_y = 660
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"
scene.view_settings.exposure = -0.15
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
light = next(obj for obj in scene.objects if obj.type == "LIGHT")
light.rotation_euler = (0.85, -0.45, -0.52)
light.data.angle = 0.02
light.data.energy = 2.3
camera = scene.camera
rotation = Vector((-0.55, 0.88, -0.73)).to_track_quat("-Z", "Y")
camera.rotation_euler = rotation.to_euler()
camera.data.ortho_scale = float(size)
camera.data.clip_end = 1200
camera.location = center + rotation @ Vector((0, 0, 100))
scene.render.filepath = str(Path(destination).resolve())
bpy.ops.render.render(write_still=True)
