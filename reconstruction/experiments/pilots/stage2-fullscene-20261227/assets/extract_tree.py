import bpy
from collections import Counter
import numpy as np
from pathlib import Path
import sys
args=sys.argv[sys.argv.index("--")+1:]
obj=bpy.data.objects[args[0]]
mesh=obj.data
vertices=np.empty((len(mesh.vertices),3),np.float32)
mesh.vertices.foreach_get("co",vertices.ravel())
matrix=np.array(obj.matrix_world,np.float64)
vertices=vertices@matrix[:3,:3].T+matrix[:3,3]
mesh.calc_loop_triangles()
tri=np.empty((len(mesh.loop_triangles),3), np.int32)
material=np.empty(len(tri),np.int32)
mesh.loop_triangles.foreach_get("vertices",tri.ravel())
mesh.loop_triangles.foreach_get("material_index",material)
materials=np.array([m.name for m in mesh.materials])
print("mesh",obj.name,len(vertices),len(tri),materials.tolist())
for i,name in enumerate(materials):
 p=vertices[np.unique(tri[material==i])]
 print(name,len(p),np.quantile(p,[0,.005,.05,.5,.95,.995,1],axis=0))
np.savez_compressed(args[1],vertices=vertices,triangles=tri,material=material,materials=materials)
