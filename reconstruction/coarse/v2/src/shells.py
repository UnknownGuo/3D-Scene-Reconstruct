"""Limit vertical lifting of footprints to occupied columns. Preserve verified overhead pieces.
Use one footprint and one object identifier per source, and leave signed differences auditable."""
from clockwork import *
from common import Grid,Scene,base,groupfile,components,tile_name,decode
from buildings import solid
from terrain import interior
from shapely.geometry import shape,mapping
from scipy import ndimage as ndi
import shapely as sh,trimesh as tm
def carve(poly,xy,s):
    if len(xy)<5:return poly
    a=xy-.5*s;b=xy+.5*s
    mask=sh.union_all(sh.box(a[:,0],a[:,1],b[:,0],b[:,1]),grid_size=.005)
    # Join consecutive half-metre cells. No appendages outside the original footprint.
    mask=mask.buffer(.36,quad_segs=2).buffer(-.34,quad_segs=2)
    chunks=[piece.buffer(.07,quad_segs=1).simplify(.36) for piece in components(mask) if piece.area>=1.35]
    if not chunks:return poly
    cut=poly.difference(sh.union_all(chunks))
    keep=[k for k in components(cut) if k.area>.07]
    keep.sort(key=lambda x:-x.area)
    # A collection of isolated sub-facade slivers cannot support a tower. Preserve
    # the old footprint if the cut would remove a separate substantial wing.
    if not keep or sum(z.area for z in keep[1:])>.02*poly.area or (len(keep)>1 and keep[1].area>5):return poly
    part=keep[0]
    if part.area<.61*poly.area or part.area<14:return poly
    clean=part.simplify(.04)
    if clean.difference(poly).area<.001:part=clean
    if not part.is_valid or part.geom_type!='Polygon':return poly
    return part
def run(dest,vertical=False):
    s=Scene();g,d=base(s)
    a=dict(np.load(wk/'wall.npz'));r,c=a['rc'].T;xy=g.xy(r,c)
    h=a['h'];ht=np.load(wk/'cloud.npz')['maxz'][r,c]-d['terrain'][r,c]
    points=np.load(wk/'cloud.npz')['cnt'][r,c]
    # A single high triangle or one unconfirmed green reflection cannot support a solid facade.
    near=(a['low']>=3)&(a['empty_lo']>=4)&(a['lower']<3)&(a['lo']>=np.minimum(7,h*.90))
    clear=(a['air']>=np.maximum(5,h*.66))&(a['hard']>=3)&(a['supported']<4)&(a['wall']<6)
    low=(a['low']>=2)&(ht<2.25)&(a['hard']>=3)&(a['wall']<5)
    upper=((ht>=h-1.7)&(points>=3))|(a['frozen_top']>0)
    outside=~upper&((near&low)|(clear&(ht<h-2)&(a['supported']<3)))
    if vertical:
        # A fixed cap on occupied samples biases the test against tall buildings.
        # Use the fraction of the full column with repeated through-rays and require
        # loss of top support. Always retain the original top if it is substantiated.
        shaft=(h>=10)&(a['air']>1.20*h)&(a['hard']>.55*h)&(a['supported']<.13*h)&(a['wall']<.30*h)
        outside|=shaft&~upper&(ht<h-2)
    portal=near&upper&(a['wall']<3)&(a['lower']<2)&(a['hard']>=3)
    fp=get(before/'footprints.json');objs=[];rows=[];audit=[]
    source=Scene();source.work=before
    old={t['id']:(v,f)for t,v,f,_ in decode(source,'buildings')}
    for i,b in enumerate(fp):
        sel=(a['idx']==i+1);bid=b['id']
        prev=shape(b['poly']);top=b['top'];bottom=b['foot']
        mass=carve(prev,xy[sel&outside],g.s)
        base0=carve(mass,xy[sel&portal],g.s)
        opened=mass.area-base0.area
        opening=None
        if opened>1.15:
            subset=sel&portal&sh.contains_xy(mass.difference(base0),*xy.T)
            if subset.sum()>4:
                opening=min(top-.65,float(np.median(d['terrain'][r[subset],c[subset]]+np.clip(1+.5*a['lo'][subset],2.55,7.5))))
        if opening is None or opening-bottom<2.4:base0=mass;opening=None
        loss=prev.area-base0.area
        if loss<.35:mass=prev;base0=prev;opening=None
        upper_info=[];keep=True
        if base0 is prev:
            v,f=old[bid];upper_info=b['upper']
        else:
            try:
                parts=[solid(base0,bottom,opening or top)]
                if opening is not None:parts.append(solid(mass,opening,top))
                for cap in b['upper']:
                    for q in components(shape(cap['poly']).intersection(mass)):
                        if q.area<1.:continue
                        parts.append(solid(q,top,cap['z']))
                        upper_info.append(dict(poly=mapping(q),z=cap['z']))
                mesh=tm.util.concatenate(parts)
                v,f=mesh.vertices,mesh.faces
                if mesh.area_faces.min()<.000001 or not mesh.is_watertight:keep=False
            except (ValueError,RuntimeError):keep=False
            if not keep:
                mass=prev;base0=prev;opening=None;v,f=old[bid];upper_info=b['upper']
        xy0=np.array(base0.centroid.coords[0])
        rec={k:z for k,z in b.items() if k not in ['upper','poly','detail']}
        rec.update(xy=xy0,tile=tile_name(xy0,s.config['tile_m']),in_core=bool(g.value(d['core'],xy0,False)),area=base0.area,
              holes=len(base0.interiors),caps=len(upper_info),opening=opening,cut=prev.area-base0.area,source_area=prev.area,overhang=mass.area-base0.area)
        if rec['cut']>0:rec['uncertain']=True
        objs.append((rec,v,f,None))
        rows.append(dict(**rec,detail=b['detail'],poly=mapping(base0),upper=upper_info,mass=mapping(mass)))
        audit.append(dict(id=bid,tested=int(sel.sum()),outside=(sel&outside).sum(),portal=(sel&portal).sum(),kept=keep,area=rec['area'],cut=rec['cut'],overhang=rec['overhang']))
    s.work=dest;dest.mkdir(exist_ok=True,parents=True)
    dump(dest/'footprints.json',rows);dump(dest/'wall-review.json',audit)
    groupfile(s,'buildings',objs)
    print('cut',len([i for i in audit if i['cut']>.2]),'total',sum(i['cut'] for i in audit),'overhang',sum(i['overhang'] for i in audit),'rollback',sum(not i['kept'] for i in audit))
    print(sorted([(i['id'],round(i['cut'],1),round(i['overhang'],1))for i in audit],key=lambda a:-a[1])[:12])
if __name__=='__main__':run(V/'review/facadeB')
