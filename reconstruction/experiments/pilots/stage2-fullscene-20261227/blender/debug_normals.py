import sys, numpy as np, bpy, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model_contract import attribute, get
o=bpy.data.objects["Terrain"]
m=o.data
water=attribute(m,"radio_class")==6
def cmp(stage):
    smooth=get(m.polygons,"use_smooth",np.bool_)
    print(stage, "count",len(water),"water",water.sum(),"smooth",smooth.sum(), "mismatch",np.count_nonzero(smooth != ~water),get(m.polygons,"use_smooth",np.bool_).dtype)
    print("attributes",list(m.attributes.keys()))
    ii=np.flatnonzero(smooth != ~water)
    print([ (int(i), bool(water[i]),m.polygons[int(i)].use_smooth) for i in ii[:15] ])
cmp("loaded")
m.polygons.foreach_set("use_smooth", np.ascontiguousarray(~water))
cmp("smooth set")
m.set_sharp_from_angle(angle=math.radians(30))
cmp("edge set")
m.update()
cmp("updated")
