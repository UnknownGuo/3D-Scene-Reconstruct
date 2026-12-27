"""Typed candidate geometry, host attachment, and reversible façade openings."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely as sh
from scipy.spatial.transform import Rotation
from inputs import host, projection, render

Z = np.array([0., 0., 1.])
OPEN = {"window", "door", "guarded_bay", "shutter", "picture_window", "framed_window", "security_grille"}
ROOF = {"hvac", "solar_thermal", "pv_array", "chimney", "vent", "duct", "tank"}
SIZES = {
    "solar_thermal": (.65, 3.6, .36, 2.5), "hvac": (.3, 5.8, .22, 4.5),
    "pv_array": (.6, 16, .45, 10), "chimney": (.18, 2.5,.16,2.5), "vent": (.11,1.7,.09,1.6),
    "duct": (.28,12,.16,2.8), "tank": (.34,3,.32,3),
}

def unit(v):
    return v/max(1e-12,np.linalg.norm(v))

def anchors(p, normal, width):
    u = unit(np.cross(Z,normal))
    return np.array([p-u*width/2,p+u*width/2])

@lru_cache(maxsize=5)
def primitive(kind):
    if kind == "box":
        xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.5
    else:
        angles=np.arange(24)*np.pi/12
        xy=np.c_[np.cos(angles),np.sin(angles)]*.5
    n=len(xy)
    pts=np.r_[np.c_[xy,np.full(n,-.5)],np.c_[xy,np.full(n,.5)]]
    faces=[]
    for i in range(1,n-1):
        faces.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n
        faces.extend([[i,j,j+n],[i,j+n,i+n]])
    return pts, np.asarray(faces,dtype="i")

def part(name, pos, sizes, rotation=np.eye(3), shape="box", mat="steel", basis="prior"):
    return dict(name=name, shape=shape, pos=np.asarray(pos,float), size=np.asarray(sizes,float),
                rotation=np.asarray(rotation,float), mat=mat, basis=basis, source="inferred")

def solid(p):
    if p["shape"]=="mesh":
        vertices,faces=np.asarray(p["vertices"]),np.asarray(p["triangles"],"i")
    else:
        vertices,faces=primitive(p["shape"])
        vertices=vertices*np.asarray(p["size"])
    return vertices @ np.asarray(p["rotation"]).T+p["pos"],faces

def scene_mesh(mesh, objects):
    vertices=[mesh["xyz"]]
    faces=[mesh["f"]]
    ids=[np.full(len(faces[0]),-1,dtype="i")]
    count=len(vertices[0])
    for i,o in enumerate(objects):
        for p in o["parts"]:
            v,f=solid(p)
            vertices.append(v)
            faces.append(f+count)
            ids.append(np.full(len(f),i,dtype="i"))
            count+=len(v)
    return np.vstack(vertices),np.vstack(faces),np.concatenate(ids)

def house_render(camera,mesh,objects):
    v,f,i=scene_mesh(mesh,objects)
    depth,fids=render(camera,v,f)
    ids=np.where(fids>=0,i[fids],-1)
    return depth,ids

@dataclass
class Planar:
    gid: int
    normal: np.ndarray
    offset: float
    u: np.ndarray
    region: object
    selection: np.ndarray
    supported_area: float

class Host:
    def __init__(self,key):
        self.key=key
        self.data=host(key)
        self.xyz=self.data["xyz"]
        self.tri=self.xyz[self.data["f"]]
        normal=np.cross(self.tri[:,1]-self.tri[:,0],self.tri[:,2]-self.tri[:,0])
        self.areas=np.linalg.norm(normal,axis=1)*.5
        self.normals=normal/np.maximum(2*self.areas[:,None],1e-20)
        self.groups=self.data["groups"]
        names=self.data["meta"]["group_names"]
        roofs=[int(i) for i,name in names.items() if name.startswith("roof")]
        walls=[int(i) for i,name in names.items() if name.startswith("wall")]
        self.roof_ids=np.flatnonzero(np.isin(self.groups,roofs)&(self.normals[:,2]>.15))
        self.roof_polys=sh.polygons(self.tri[self.roof_ids,:,:2])
        self.roof_tree=sh.STRtree(self.roof_polys)
        self.planes={}
        for g in walls:
            sel=np.flatnonzero((self.groups==g)&(self.areas>1e-7)&(np.abs(self.normals[:,2])<.14))
            if not len(sel):
                continue
            n=self.normals[sel[np.argmax(self.areas[sel])]].copy()
            if abs(n[2])>.05:
                continue
            n[2]=0
            n=unit(n)
            u=unit(np.cross(Z,n))
            d=float(np.median(self.tri[sel]@n))
            sel=sel[np.max(np.abs(self.tri[sel]@n-d),axis=1)<.035]
            if not len(sel):
                continue
            t=self.tri[sel]
            poly=sh.make_valid(sh.union_all(sh.polygons(np.stack([t@u,t[:,:,2]],axis=-1)),grid_size=1e-6))
            self.planes[g]=Planar(g,n,d,u,poly,sel,float(self.areas[sel].sum()))

    def roof(self, xy, near=None):
        row=self.roof_tree.query(sh.Point(xy),predicate="intersects")
        ids=self.roof_ids[row]
        if not len(ids):
            return None
        t=self.tri[ids,0]
        n=self.normals[ids]
        heights=t[:,2]-np.sum((xy-t[:,:2])*n[:,:2],axis=1)/n[:,2]
        try_index=int(np.argmax(heights) if near is None else np.argmin(np.abs(heights-near)))
        return float(heights[try_index]),n[try_index],int(self.groups[ids[try_index]])

    def nearest_wall(self, point, old_normal, width, height, max_gap):
        options=[]
        for plane in self.planes.values():
            if plane.normal@old_normal < .84:
                continue
            diff=plane.normal@point-plane.offset
            if abs(diff)>max_gap:
                continue
            q=point-diff*plane.normal
            if q[2]<self.xyz[:,2].min()-.12:
                continue
            strip=sh.box(q@plane.u-width*.42,q[2]+.025,q@plane.u+width*.42,q[2]+height*.94)
            if plane.region.intersection(strip).area/strip.area<.84:
                continue
            options.append((abs(diff),plane,q))
        return min(options,key=lambda r:r[0]) if options else None

def outline(o):
    if "quad" in o:
        return np.asarray(o["quad"])
    return np.vstack([solid(p)[0] for p in o["parts"] if p["name"] not in {"foot","stand","fan_guard","cell_grid"}]
                      or [solid(p)[0] for p in o["parts"]])

def projection_box(camera,points):
    uv,z=projection(camera,points)
    if (z<=.05).any() or not np.isfinite(uv).all():
        return None
    a,b=uv.min(0),uv.max(0)
    return np.r_[a,b]

def add_opening(o,h,geom,cut=True):
    plane=h.planes[geom["face"]]
    p=np.asarray(geom["xyz"],float)
    w=float(geom["w"])
    height=float(geom["h"])
    n,u=plane.normal,plane.u
    a,b=anchors(p,n,w)
    quad=np.stack([a,b,b+Z*height,a+Z*height])
    rot=np.c_[u,Z,n]
    t=min(.07,.12*min(w,height))
    setback=.095 if cut else -.021
    l=w/2-t/2
    solid_depth=.13 if cut else .037
    parts=[]
    for suffix,s in (("left",-1),("right",1)):
        parts.append(part("jamb_"+suffix,p+s*l*u+Z*height/2-.036*n if cut else p+s*l*u+Z*height/2+.031*n,[t,height,solid_depth],rot,"box","frame"))
    for suffix,z in (("sill",t/2),("head",height-t/2)):
        parts.append(part(suffix,p+Z*z-.036*n if cut else p+Z*z+.031*n,[w,t,solid_depth],rot,"box","frame"))
    if o["kind"]=="window" and w>=.7:
        parts.append(part("mullion",p+Z*height/2-setback*n,[t*.68,height-t,.034],rot,"box","frame"))
    parts.append(part("glazing" if o["kind"]=="window" else "leaf",p+Z*height/2-setback*n,
                      [w-1.45*t,height-1.45*t,.025],rot,"box","glass" if o["kind"]=="window" else "door","prior"))
    o.update(quad=quad,parts=parts,geom=geom,contacts=[],cut=bool(cut),source="observed_support")

def roofs_geometry(o,h,geom):
    k=o["kind"]
    x,y=geom["xyz"][:2]
    width,length=geom["w"],geom["l"]
    theta=geom["angle"]
    u=np.array([np.cos(theta),np.sin(theta),0.])
    v=np.cross(Z,u)
    rot=np.c_[u,v,Z]
    rs=[np.array([x,y])+s*u[:2]*width*.38+t*v[:2]*length*.36 for s,t in ((-1,-1),(-1,1),(1,-1),(1,1))]
    rests=[h.roof(r,geom.get("base")) for r in rs]
    center=h.roof([x,y],geom.get("base"))
    if center is None or any(r is None for r in rests):
        return False
    if len({rr[2] for rr in rests})>1 and max(rr[0] for rr in rests)-min(rr[0] for rr in rests)>.22:
        return False
    lev=[r[0] for r in rests]
    if max(lev)-min(lev)>min(1.3,.8*max(width,length)):
        return False
    top=max(lev)+.15
    p=np.array([x,y,top])
    parts=[]
    if k=="solar_thermal":
        left=p-v*length*.39
        right=p+v*length*.39+Z*max(.27,length*.44)
        span=right-left
        rack_rot=np.c_[u,unit(span),unit(np.cross(u,span))]
        parts.append(part("collector",.5*(left+right),[width,np.linalg.norm(span),.045],rack_rot,mat="solar"))
        for s in np.linspace(-.43,.43,int(np.clip(width/.075,6,24))):
            parts.append(part("collector_tube",.5*(left+right)+s*width*u+np.cross(u,unit(span))*.022,
                              [.040,.04,np.linalg.norm(span)],np.c_[u,-np.cross(u,unit(span)),unit(span)],"cylinder","solar"))
        parts.append(part("reservoir",right+Z*.12,[min(.48,width*.22),min(.48,width*.22),width*1.05],
                          np.c_[v,Z,u],"cylinder","enamel"))
    elif k=="pv_array":
        rack=rot@Rotation.from_rotvec(np.array([.24,0.,0.])).as_matrix()
        parts.append(part("module",p+Z*(.08+length*.13),[width,length,.055],rack,mat="solar"))
    elif k in ("hvac","duct"):
        height=min(1.5,max(.20,min(width,length)*(.62 if k=="hvac" else .48)))
        parts.append(part("casing",p+Z*height/2,[width,length,height],rot,mat="enamel"))
        if k=="hvac":
            count=2 if width>1.3*length else 1
            diameter=min(width/count,length)*.53
            for s in np.linspace(-.24,.24,count) if count==2 else [0.]:
                parts.append(part("fan",p+s*width*u+Z*(height+.016),[diameter,diameter,.034],rot,"cylinder","dark"))
    else:
        height=min(1.5,max(.27,max(width,length)*(.95 if k in ("chimney","tank") else .48)))
        parts.append(part("body",p+Z*height/2,[width,length,height],rot,
                          "cylinder" if k in ("vent","tank") else "box","enamel"))
        parts.append(part("cap",p+Z*(height+.04),[width*1.06,length*1.06,.08],rot,mat="steel"))
    body = Recheck.parts_clearance(parts,h)
    if not np.isfinite(body) or body<-.035:
        return False
    contact=[]
    for xy,z,surface in zip(rs,lev,rests):
        foot=np.r_[xy,z]
        end=np.r_[xy,top]
        gap=top-z
        if gap>.95:
            return False
        n=surface[1]
        u0=unit(u-n*(n@u))
        parts.append(part("foot",foot+n*.009,[.13,.13,.018],np.c_[u0,np.cross(n,u0),n],mat="steel"))
        parts.append(part("stand",.5*(foot+end),[.055,.055,gap],mat="steel"))
        contact.append([foot,end])
    o.update(parts=parts,contacts=contact,geom=geom,source="observed_support",cut=False,clearance_m=body)
    return True

class Recheck:
    @staticmethod
    def parts_clearance(parts,h):
        arrays=[]
        for p in parts:
            if p["name"] in {"foot","stand","fan_guard","gasket"}:
                continue
            v,f=solid(p)
            t=v[f]
            arrays.append(np.vstack([v,t.mean(1),((t+np.roll(t,1,axis=1))/2).reshape(-1,3)])[::max(1,len(t)//24)])
        outcomes=[]
        for q in np.vstack(arrays):
            r=h.roof(q[:2])
            if r is not None:
                outcomes.append(q[2]-r[0])
        return min(outcomes) if outcomes else float("nan")

def compile_holes(h, objects):
    removed=np.zeros(len(h.data["f"]),bool)
    added=[]
    applied=set()
    for gid in sorted({o["geom"]["face"] for o in objects if o.get("cut")}):
        pl=h.planes[gid]
        requests=[]
        for o in sorted((q for q in objects if q.get("cut") and q["geom"]["face"]==gid),key=lambda p:-p.get("score",0)):
            x=o["geom"]["xyz"]@pl.u if isinstance(o["geom"]["xyz"],np.ndarray) else np.asarray(o["geom"]["xyz"])@pl.u
            z=o["geom"]["xyz"][2]
            w=o["geom"]["w"]
            y=o["geom"]["h"]
            hole=sh.box(x-w/2+.006,z+.006,x+w/2-.006,z+y-.006)
            if not pl.region.contains(hole.buffer(.020)) or any(hole.distance(prev)<.025 for _,prev in requests):
                continue
            requests.append((o,hole))
        if not requests:
            continue
        tri=h.tri[pl.selection]
        polygons=sh.polygons(np.stack([tri@pl.u,tri[:,:,2]],axis=-1))
        cuts=sh.union_all([x[1] for x in requests])
        mask=sh.intersects(polygons,cuts)
        original=sh.union_all(polygons[mask])
        if original.is_empty or not original.covers(cuts):
            continue
        surface=original.difference(cuts)
        if not surface.is_valid or abs(original.area-surface.area-cuts.area)>1e-5:
            continue
        ts=sh.get_parts(sh.constrained_delaunay_triangles(surface))
        if not len(ts):
            continue
        t=sh.get_coordinates(ts).reshape(-1,4,2)[:,:3]
        v=t[:,:,0,None]*pl.u+t[:,:,1,None]*Z+pl.offset*pl.normal
        normal=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        reverse=normal@pl.normal<0
        v[reverse]=v[reverse][:,[0,2,1]]
        if abs(sh.area(ts).sum()-surface.area)>1e-5:
            continue
        removed[pl.selection[mask]]=True
        added.append(v.reshape(-1,3))
        applied.update(o["id"] for o,_ in requests)
    vertices=np.vstack([h.xyz]+added)
    f=h.data["f"][~removed]
    if added:
        f=np.vstack([f,np.arange(len(h.xyz),len(vertices)).reshape(-1,3)])
    return dict(xyz=vertices,f=f,removed_faces=np.flatnonzero(removed)),applied
