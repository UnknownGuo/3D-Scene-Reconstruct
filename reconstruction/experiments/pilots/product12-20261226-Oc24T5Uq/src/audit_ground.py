"""Proof on exported bytes. The solver uses material pieces, the edit layer uses the welded master.
Rebuild the shared index set from pieces and cast against the pieces, without other objects.
"""
from core import *
from rtmodel import FACETS,digest,readmesh
import mitsuba as mi
mi.set_variant(os.environ.get("P12_RT_BACKEND","llvm_ad_mono_polarized"))
import drjit as dr
dr.set_thread_count(4)
import argparse,sys,ctypes as ct
def hit(scene,x,d):
    x=mi.Point3f(np.ascontiguousarray(x.T,dtype='f4'))
    d=mi.Vector3f(np.ascontiguousarray(d.T,dtype='f4'))
    return scene.ray_intersect_preliminary(mi.Ray3f(x,d)).t.numpy().copy()
def probe(scene,master,a,x,h,ledger=None):
    # Endpoints on material seams are included. Do not demand the same label on a tie.
    d=x-a;L=np.linalg.norm(d,axis=1)
    d=d/L[:,None]
    u=hit(scene,a,d);v=hit(master,a,d)
    i=np.isfinite(u);j=np.isfinite(v)
    r=i&j
    info={}
    if ledger is not None and not i.all():
        direct=(~i).nonzero()[0]
        o=a[direct].astype('f4');k=d[direct].astype('f4')
        ledger.append((o,k))
        # A reversible sensitivity check only, not a substitute for the original ray.
        # Test four origin offsets and retain any unresolved samples and both directions.
        sensitivity={}
        for eps in (.0001,.001):
            moved=np.stack([o+np.array([dx,dy,0],dtype='f4')*eps for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]])
            blocks=np.stack([hit(scene,m0,k)for m0 in moved])
            ok=np.isfinite(blocks)
            sensitivity[str(eps)]=dict(any_hit=int(ok.any(0).sum()),all_four=int(ok.all(0).sum()),median_minimum_m=float(np.median(blocks.min(0)))if ok.any(0).all() else None)
        info['parallel_sensitivity']=sensitivity
    return dict(**info,n=len(a),piece_misses=int((~i).sum()),master_misses=int((~j).sum()),miss_only_in_pieces=int((~i&j).sum()),
       delta_over_mm=int((np.abs(u[r]-v[r])>.001).sum()),max_hit_difference_m=float(np.max(np.abs(u[r]-v[r]),initial=0.)),
       above_or_at_target=int((i&(u<=L+h)).sum()),late_both=int((i&(u>L+h)&j&(v>L+h)).sum()))
def across(scene,master,points,direction,l,u,ledger):
    # Both endpoints inside XY, from above the highest vertex to below the lowest vertex.
    # Every such continuous segment must cross the terrain, even at a vertical riser.
    # Make the angular spread depend on the distance to the domain's outer edge.
    xy=points[:,:2];z=points[:,2:];a=float(u[2])+2.;b=float(l[2])-2.
    d=np.asarray(direction,float)
    span=np.maximum(a-z,z-b)
    reach=np.minimum(u[:2]-xy,xy-l[:2])
    direction=np.sign(d)*np.minimum(np.abs(d),np.maximum(reach*.9/span,0))
    start=np.c_[xy+direction*(a-z),np.full(len(xy),a)]
    end=np.c_[xy+direction*(b-z),np.full(len(xy),b)]
    return probe(scene,master,start,end,.001,ledger)
def certify(v,f,ledger,folder):
    if not ledger:return dict(n=0,hits=0,miss=0)
    witness_file=Path(folder)
    o=np.ascontiguousarray(np.concatenate([a for a,b in ledger]),dtype='f4')
    steps=np.ascontiguousarray(np.concatenate([b for a,b in ledger]),dtype='f4')
    witness=np.full(len(o),-1,'i4')
    k=ct.CDLL(str(P/'work/certify_rays.so')).certify
    k.restype=ct.c_int;k.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    hits=k(len(f),v.ctypes.data,f.ctypes.data,len(o),o.ctypes.data,steps.ctypes.data,witness.ctypes.data)
    req(hits>=0 and hits==(witness>=0).sum(),'independent ray checker')
    witness_file.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(witness_file,origin=o,direction=steps,face=witness)
    return dict(n=len(o),hits=hits,miss=len(o)-hits,seam_witnesses=sha(witness_file),engine='CGAL exact predicates on the same float32 ray and serialized vertices',
                code=sha(P/'src/certify_rays.cpp'),binary=sha(P/'work/certify_rays.so'))
def check(d,out):
    md=load(d/'manifest.json');mesh=md['terrain']
    req(md['export_scope']=='scene'and md['mode']=='welded','scope')
    v,f=readmesh(d/mesh['file']);nf=len(f)
    req(digest(v)==mesh['xyz_sha256']and digest(f)==mesh['tri_sha256'],'master geometry')
    req(sha(d/'topology/surface.npz')==md['terrain_index_sha256'],'surface index')
    dtype=FACETS
    labels=np.memmap(d/'faces.bin',dtype=dtype,mode='r')
    opts=lambda fp:dict(type='ply',filename=str(fp.resolve()),face_normals=True)
    scene={'type':'scene'}
    with np.load(d/'topology/surface.npz')as h:
        extra=np.zeros(len(f),np.int16);m=h['material'];ev=h['evidence'];g=h['groups']
        for record in md['objects']:
            if record['kind']!='terrain':continue
            key=record['id'];scene[key]=opts(d/record['mesh'])
            x,t=readmesh(d/record['mesh']);ix=h[key+'_index'];a=h[key+'_faces']
            np.add.at(extra,a,1)
            req(np.array_equal(x,v[ix])and np.array_equal(f[a],ix[t]),'piece mismatch')
            l=labels[record['face_start']:record['face_start']+len(t)]
            req(np.array_equal(l['material'],m[a])and np.array_equal(l['evidence'],ev[a])and np.array_equal(l['group'],g[a]),'label mismatch')
            req(np.all(m[a]==md['material_names'].index(record['material'])),'material membership')
        req((extra==1).all(),'piece gap or duplication')
    # Edge incidence on the real master. Work with sorted directed half edges, keep opposite orientation.
    a=f.reshape(-1).astype('i8');b=np.roll(f,-1,axis=1).reshape(-1).astype('i8')
    nv=len(v);key=np.minimum(a,b)*nv+np.maximum(a,b)
    order=np.argsort(key,kind='quicksort');ids=key[order]
    req(not np.any(ids[2:]==ids[:-2]),'nonmanifold edge')
    paired=ids[1:]==ids[:-1]
    ib=np.flatnonzero(~np.r_[paired,False]&~np.r_[False,paired]);o=order[ib]
    l=v.min(0);u=v.max(0)
    valid=np.zeros(len(o),bool)
    for coord in (0,1):
        for side in (l[coord],u[coord]):valid|=(v[a[o],coord]==side)&(v[b[o],coord]==side)
    req(valid.all(),'internal open edges')
    rim=np.linalg.norm(v[a[o]]-v[b[o]],axis=1)
    seam=[]
    for pos in range(0,len(paired),450000):
        j=np.flatnonzero(paired[pos:pos+450000])+pos
        x=order[j];y=order[j+1];req((a[x]==b[y]).all()and (b[x]==a[y]).all(),'orientation')
        seam.append(x[m[x//3]!=m[y//3]])
    seams=np.concatenate(seam)
    q=(v[a[seams]].astype('f8')+v[b[seams]])*.5
    diff=v[a[seams]].astype('f8')-v[b[seams]]
    length=np.linalg.norm(diff[:,:2],axis=1);active=length>0
    residual=(u[0]-l[0])*(u[1]-l[1]);integral=0.
    del order,a,b,key,ids,ib,paired,diff
    model=mi.load_dict(scene);orig=mi.load_dict(dict(type='scene',master=opts(d/mesh['file'])))
    n=outside=missing=wrong=cuts=0;maximum=0.
    for first in range(0,len(f),180000):
        p=v[f[first:first+180000]].astype('f8')
        cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        req(np.all(cross[:,2]>=0),'non-monotone floor')
        top=cross[:,2]>0;integral+=float(cross[:,2].sum()/2)
        u0=p[top].mean(axis=1)
        d0=np.broadcast_to([0.,0.,-1.],u0.shape)
        t=hit(model,u0+[0.,0.,2.],d0)
        n+=len(t);outside+=int((~top).sum())
        good=np.isfinite(t)
        missing+=int((~good).sum());wrong+=int((np.abs(t[good]-2.)>.001).sum());cuts+=int((t<.02).sum())
        maximum=max(maximum,float(np.max(np.abs(t[good]-2.),initial=0.)))
    req(abs(integral-float(residual))<=max(.00001,1e-6*integral),'projected footprint area')
    # A slight symmetric offset into each side, plus the exact seam, avoids overlooking leakage
    # hidden behind a lucky choice of side. The full border is kept, including the added band.
    center=q[active]
    tests={}
    for label,offset in [('vertical',[0.,0.,2.]),('slant_A',[1.37,-.61,2.]),('slant_B',[-1.37,.61,2.])]:
        tests[label]=probe(model,orig,center+offset,center,.001)
    for i,epsilon in enumerate((-.001,.001)):
        p0=center+np.array([epsilon,-epsilon,0])
        ok=((p0[:,:2]>l[:2])&(p0[:,:2]<u[:2])).all(1);xx=p0[ok]
        tests['offset_'+str(i)]=probe(model,orig,xx+[0.,0.,8.],xx,.001)
    through={};ledger=[]
    for dx,dy,name in [(0,0,'vertical'),(.685,-.305,'slant_A'),(-.685,.305,'slant_B')]:
        through[name]=across(model,orig,center,(dx,dy),l,u,ledger)
    for i,epsilon in enumerate((-.001,.001)):
        through['offset_'+str(i)]=across(model,orig,center+[epsilon,-epsilon,0],(0,0),l,u,ledger)
    proof=certify(v,f,ledger,out)
    bnd=len(o);nt=len(seams)
    passed=missing==0 and wrong==0 and all(not t['piece_misses'] and not t['delta_over_mm']for t in through.values())
    return dict(backend=mi.variant(),site=md['site'],stage=md['stage'],manifest=sha(d/'manifest.json'),terrain_xyz=mesh['xyz_sha256'],terrain_faces=mesh['tri_sha256'],
         terrain_source=md['entities']['Terrain']['source_hash'],physical_material_pieces=len(scene)-1,faces=nf,top=n,vertical_connectors=outside,internal_open_edges=0,
         nonmanifold_edges=0,perimeter_edges=bnd,outer_length_m=float(rim.sum()),projected_area_m2=integral,
         bound_area_m2=float(residual),all_faces_reassembled_once=True,material_seams=nt,horizontal_seams=len(center),
         centroid_rays=n,centroid_misses=missing,centroid_deviation_over_mm=wrong,max_abs_m=maximum,buried_at_centroid=cuts,local_seam_tests=tests,seam_tests=through,local_note='The fixed offsets at material junctions include positions under a taller side or leaving the XY range. Keep these diagnostics distinct from segments entirely inside the footprint.',
         acceptance_scope='Export continuity only. Triangle-centre probes start 2 m above exported geometry. Seam checks cross from z_max+2 to z_min-2 while staying inside the XY domain. Absolute sightline protection is checked separately.',
         passed=passed,geometry_pass=bool(missing==0 and wrong==0 and proof['miss']==0 and all(t['miss_only_in_pieces']==0 and not t['delta_over_mm']for t in through.values())),
         independent_check=proof,code=sha(__file__))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('out',type=Path);ap.add_argument('roster',nargs='*');ar=ap.parse_args()
    failed=[]
    for site in ar.roster or sites:
        raw=check(ar.root/site/'rt',ar.out/(site+'_proof.npz'))
        save(ar.out/(site+'.json'),raw)
        if not raw['passed']:failed.append(site)
        print('floor',site,raw['independent_check']['n'],raw['independent_check']['miss'],raw['centroid_rays'],raw['centroid_misses'],raw['max_abs_m'],raw['material_seams'],[(name,t['piece_misses'],t['delta_over_mm'])for name,t in raw['seam_tests'].items()],flush=True)
    if failed:sys.exit('gaps '+str(failed))
