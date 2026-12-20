"""Functional shapes only. Geometry is metric, scale and rotation are supplied at placement."""
import numpy as np
from cars import Catalog
def tracked():
    # A simple tracked base, working body and sloping raised envelope.
    # No attempt to reconstruct moving parts outside the fitted footprint.
    verts=[];tri=[]
    def segment(x0,x1,y0,y1,a,b,c,d):
        base=len(verts)
        verts.extend([[x0,y0,a],[x1,y0,b],[x1,y1,b],[x0,y1,a],
                      [x0,y0,c],[x1,y0,d],[x1,y1,d],[x0,y1,c]])
        for i,j,k,l in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            tri.extend([[base+i,base+j,base+k],[base+i,base+k,base+l]])
    for a in [-1.25,.68]:
        segment(-2.62,1.05,a,a+.57,0,0,.78,.78)
    segment(-3,1.0,-1.13,1.13,.78,.78,1.84,1.84)
    segment(-1.1,.9,.12,1.06,1.84,1.84,2.97,2.97)
    segment(-.21,1.49,-.62,-.075,1.84,2.66,2.36,3.14)
    segment(1.49,3,-.62,-.075,2.66,.77,3.14,1.34)
    return dict(v=np.asarray(verts,'f8'),f=np.asarray(tri,'i4'),
        contacts=np.array([[x,y,0.]for x in (-2.62,1.05)for y in (.965,-.965)]))
class ExtendedCatalog(Catalog):
    def __init__(self,s):
        super().__init__(s)
        self.models['tracked']=tracked()
        self.choices['tracked']=dict(dims=[6.,2.50,3.14])
def suggestion(q,clip,top):
    # Standard passenger families retain the fit; only clear, repeated large-body
    # evidence may overrule it. A single view never determines a new template.
    typ=q['kind'];choices=clip.get('best');agree=clip.get('agree',0)
    votes=len(clip['sources']);margin=clip.get('margin',0)
    if typ=='van' and q['size'][0]>=5 and choices=='box' and agree>=3 and margin>.5:return 'box_truck','enclosed'
    if typ not in ('box_truck','flatbed','bus','pickup') or agree<2 or agree<.70*votes:
        return typ,q.get('proxy_kind')
    if choices=='machine' and margin>=2.5:return 'tracked','tracked'
    if choices=='van' and typ=='flatbed' and margin>=1. and top>.50:return 'van','long_van'
    if choices=='stand' and margin>=2. and top>.55:return 'box_truck','enclosed'
    if choices=='tractor' and margin>=1. and typ=='box_truck' and top<.60:return 'flatbed','tractor'
    if choices=='box' and margin>=.70 and typ!='box_truck':return 'box_truck','enclosed'
    if typ=='flatbed' and top>.76:return 'box_truck','enclosed'
    return typ,q.get('proxy_kind')
