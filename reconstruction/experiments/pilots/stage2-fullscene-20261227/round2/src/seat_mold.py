"""Fit normalized CC0 visual components and source-derived RT envelopes, all in world metres."""
from pathlib import Path
from functools import lru_cache
import math,json,hashlib
import numpy as np
import trimesh as tm
from core import req,sha,load,save
from library_fx import normalize,SPECS,ROOT as F

@lru_cache(None)
def model(k):
    folder=F.parent/'library/v1';p=folder/(k+'.npz')
    req(p.is_file(),'offline normalized mold not present')
    info=load(p.with_suffix('.json'));req(sha(p)==info['sha256'] and info['license']=='CC0-1.0','template lock')
    with np.load(p)as a:v,f=a['v'],a['f']
    if k=='fence':
        import manifold3d as M
        simple=M.Manifold(M.Mesh64(v,f.astype('uint64'))).simplify(.005).to_mesh64();v,f=np.array(simple.vert_properties),np.array(simple.tri_verts,dtype='i4');v=(v-v.min(0))*info['dimensions']/np.ptp(v,axis=0)-np.r_[np.array(info['dimensions'])[:2]*.5,0.]
    return v,f,info


def rotate(v,axis,xyz):
    a,b=axis
    return v@np.array([[a,b,0.],[-b,a,0.],[0.,0.,1.]])+xyz


def shaft(kind,h):
    v,f,info=model(kind);v=v.copy();z0=v[:,2].max()
    scale=min(1.,h/z0);v*=scale
    start,end=([1.,2.35] if kind=='lamp' else [.25,1.48])
    v[:,2]+=np.clip((v[:,2]/scale-start)/(end-start),0,1)*(h-z0*scale)
    # Closed stepped body of revolution from measured cross-sections, not a blocking bounding box.
    band=np.hypot(v[:,0],v[:,1]);base=float(np.quantile(band[v[:,2]<.2*scale],.88))
    waist=float(np.quantile(band[(v[:,2]<h-.9*scale)&(v[:,2]>.45*scale)],.17))
    head=float(np.quantile(band[v[:,2]>h-.89*scale],.95))
    curve=[[0,0],[base,0],[base,.18*scale],[waist,.33*scale],[waist,h-.9*scale],
           [head,h-.66*scale],[head,h-.24*scale],[waist,h],[0,h]]
    proxy=tm.creation.revolve(np.array(curve),sections=10)
    req(proxy.is_volume,'open shaft proxy')
    return v,f,proxy.vertices,proxy.faces,dict(fit='shaft_only',zones=[start*scale,end*scale],scale=scale,delta=h-z0*scale,
        source=info['id'],sha256=info['sha256'],rt='radial source envelope')


def assemble(row,ground):
    k=row['kind'];xy=np.asarray(row['xy']);axis=np.asarray(row['axis']);h=float(row['height'])
    xyz=np.r_[xy,ground(xy)]
    if k in ('lamp','pole'):
        v,f,vr,fr,meta=shaft(k,h)
        return rotate(v,axis,xyz),f,rotate(vr,axis,xyz),fr,xyz[None,:],meta
    if k=='fence':return array(row,ground)
    if k in ('gate','bench','picnic_table'):return rigid(row,ground)
    raise ValueError('unknown template')


def join(pieces):
    vertices=[];triangles=[];i=0
    for v,f in pieces:
        vertices.append(v);triangles.append(f+i);i+=len(v)
    return np.concatenate(vertices),np.concatenate(triangles).astype('i4')


def box(extents,center):
    m=tm.creation.box(extents=extents)
    return np.asarray(m.vertices)+center,np.asarray(m.faces)


def array(row,ground):
    pv,pf,pi=model('post');rv,rf,ri=model('fence')
    xy=np.asarray(row['xy']);axis=np.asarray(row['axis']);h=row['height'];length=row['length']
    scale=h/pi['dimensions'][2];pitch=(ri['dimensions'][0]+.061)*scale
    bays=max(1,round(length/pitch));orig=scale
    if bays<=2:
        scale*=np.clip(length/(bays*pitch),.92,1.08)
        pitch*=scale/orig
    elif abs(length/pitch-bays)>.38:
        # Small uniform calibration of stock modules; the residual is split equally at the ends.
        ratio=np.clip(length/(pitch*(bays+np.sign(length/pitch-bays)*.32)),.96,1.04)
        scale*=ratio;pitch*=ratio
    lengths=np.full(bays,pitch)
    if bays==1:lengths[0]=length
    else:lengths[[0,-1]]+=(length-bays*pitch)/2
    factors=lengths/pitch
    req(max(abs(factors-1))<=.21,'end_span_distortion')
    X=np.cumsum(np.r_[0.,lengths])-length/2;points=xy+np.outer(X,axis)
    zz=ground(points);feet=np.column_stack((points,zz))
    req(np.max(abs(np.diff(zz)))<=.25,'post_step')
    import manifold3d as M
    vu=[];rt=[];end_clearance=[];trim=[];h0=pi['dimensions'][2]*scale
    for x,z in zip(X,zz):
        vu.append((pv*scale+[x,0,z],pf));rt.append(box([.068*scale,.068*scale,h0],[x,0,z+h0*.5]))
    for i,w in enumerate(lengths):
        x=X[i]+w/2;z=(zz[i]+zz[i+1])/2;slope=(zz[i+1]-zz[i])/w
        # Find two mechanical end stops independently. Zero-thickness intersections at a boolean joint fail after f32 rounding.
        stops=np.zeros(2);posts=[M.Manifold(M.Mesh64(p,ff.astype('uint64')))for p,ff in vu[i:i+2]]
        def span():
            v=rv*scale;v[:,0]=v[:,0]*(w-sum(stops))/(ri['dimensions'][0]*scale)+(stops[0]-stops[1])*.5;v[:,2]+=v[:,0]*slope+.094*scale;return v+[x,0,z]
        def gap(j):return posts[j].min_gap(M.Manifold(M.Mesh64(span(),rf.astype('uint64'))),.02)
        for j in (0,1):
            lo=0.;hi=.09*scale
            for _ in range(10):
                stops[j]=(lo+hi)/2
                if gap(j)<.0014:lo=stops[j]
                else:hi=stops[j]
            stops[j]=hi
        gt=[gap(j)for j in (0,1)];req(min(gt)>.0001 and max(gt)<.005,'end_stop conflict');end_clearance.extend(gt);trim.append(stops.tolist());vu.append((span(),rf))
        # Retain measured main rails rather than an opaque electromagnetic curtain.
        for high in (.107,1.19,2.39):
            u,f=box([w-.072*scale,.032*scale,.035*scale],[0,0,high*scale]);u[:,2]+=u[:,0]*slope
            rt.append((u+[x,0,z],f))
    v,f=join(vu);u,g=join(rt);origin=np.r_[xy,0.]
    meta=dict(fit='array',end_clearance=end_clearance,stops=trim,bays=bays,length_scales=factors.tolist(),scale=scale,source=ri['id'],sha256=ri['sha256'],
              post_sha256=pi['sha256'],rt='open metal post + three rail component envelopes')
    return rotate(v,axis,origin),f,rotate(u,axis,origin),g,feet,meta


def rigid(row,ground):
    kind=row['kind'];xy=np.asarray(row['xy']);axis=np.asarray(row['axis']);h=row['height'];length=row['length']
    key='low_bench' if kind=='bench' and h<.65 else kind
    v,f,meta=model(key);L,W,H=meta['dimensions']
    scale=float(np.clip(((length/L)**2*(h/H))**(1/3),.77,1.25))
    req(abs(L*scale-length)<.22*length and abs(H*scale-h)<.36*h,'rigid_size_conflict')
    foot=v[v[:,2]<.025];centers=[]
    for side in [-1,1]:
        leg=foot[side*foot[:,0]>0]
        if kind=='gate':centers.append([leg[:,0].mean(),leg[:,1].mean(),0.]);continue
        for depth in [-1,1]:
            q=leg[leg[:,1]*depth>0]
            if len(q):centers.append([q[:,0].mean(),q[:,1].mean(),0.])
    req(len(centers)>1,'unsupported rigid template')
    feet=rotate(np.array(centers)*scale,axis,np.r_[xy,0.]);g=ground(feet[:,:2]);base=float(np.median(g))
    req(abs(g-base).max()<.095,'support_step')
    feet[:,2]=base
    if kind=='gate':
        # Do not replace a perforated gate with an opaque wall.
        parts=[box([W,W,H],[s*(L-W)*.5,0,H/2]) for s in [-1,1]]
        parts.extend(box([L-2.1*W,.027,.045],[0,0,z]) for z in [.28*H,.76*H])
    else:
        deck=H if key in ('low_bench','picnic_table') else H*.52
        parts=[box([L,W*(.56 if kind=='picnic_table' else 1.),.05],[0,0,deck-.025])]
        if key=='bench':parts.append(box([L,.055,H-deck-.002],[0,-W/2+.03,(deck+H)/2+.001]))
        if kind=='picnic_table':parts.extend(box([L,.31,.045],[0,d*(W/2-.16),.32]) for d in [-1,1])
        parts.extend(box([.065,.065,deck-.055],[s*L*.35,0,(deck-.055)/2]) for s in [-1,1])
    u,t=join(parts);xyz=np.r_[xy,base]
    return rotate(v*scale,axis,xyz),f,rotate(u*scale,axis,xyz),t,feet,dict(fit='uniform',scale=scale,source=meta['id'],sha256=meta['sha256'],rt='separated component envelopes')