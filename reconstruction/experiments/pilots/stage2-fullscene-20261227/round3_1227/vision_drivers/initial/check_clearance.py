"""Cast measured training sight lines on the serialized ground at scene scale.
No IMU/GPS-only rays. A measured hit is never extrapolated behind the surface.
All isolated warnings are retained. Confirmation requires independent viewing directions.
"""
from core import *
from exchange import read,EV,MAT
from rtmodel import storemesh,readmesh,digest
import mitsuba as mi
mi.set_variant('llvm_ad_rgb')
import drjit as dr
dr.set_thread_count(4)
import argparse
def run(site,args):
    root=args.mesh/site
    data=args.rays/site;out=args.dest/site;out.mkdir(exist_ok=True,parents=True)
    info=load(data/'rays.json')
    req(sha(data/'rays.bin')==info['rays_sha'] and sha(data/'support.npz')==info['support'],'changed ray cache')
    inp=np.memmap(data/'rays.bin',mode='r',dtype=np.dtype([tuple(x[:2])+((x[2],)if len(x)>2 else ())for x in info['dtype']]))
    centers=np.load(data/'support.npz')['camera']
    if (root/'rt').exists():
        md=load(root/'rt/manifest.json');p=root/'rt/topology/Terrain.ply'
        with np.load(root/'rt/topology/surface.npz')as z:src=z['evidence'];m=z['material']
        reference=md['entities']['Terrain']['source_hash']
        xyz,faces=readmesh(p)
        req(md['terrain']['xyz_sha256']==digest(xyz)and md['terrain']['tri_sha256']==digest(faces),'terrain bytes')
    else:
        p=out/'terrain.ply'
        r=read(root/'Terrain.npz',True)
        xyz,faces=r['v'].astype('f4'),r['f']
        xyz[xyz==0]=0.
        reference=sha(root/'Terrain.npz')
        req(reference==load(root/'ready.json')['sha256'],'stale terrain')
        storemesh(p,xyz,faces);src=r['evidence'];m=r['mat']
    bounds=xyz.min(0)
    scene=mi.load_dict(dict(type='scene',ground=dict(type='ply',filename=str(p.resolve()),face_normals=True)))
    mesh=scene.shapes()[0]
    req(np.array_equal(mesh.vertex_positions_buffer().numpy().reshape(-1,3),xyz)and np.array_equal(mesh.faces_buffer().numpy().reshape(-1,3),faces),'geometry mismatch')
    active=[];gaps=[];hitpoints=[];prims=[];i0=[];heights=[]
    for i in range(0,len(inp),240000):
        t=inp[i:i+240000]
        c=centers[t['camera']];D=t['pos']-c;L=np.linalg.norm(D,axis=1);D/=L[:,None]
        ray=mi.Ray3f(mi.Point3f(c.T.astype('f4').copy()),mi.Vector3f(D.T.astype('f4').copy()))
        hit=scene.ray_intersect_preliminary(ray)
        idx=hit.prim_index.numpy();distance=hit.t.numpy()
        diff=L-distance
        mask=np.flatnonzero((diff>t['margin'])&np.isfinite(distance)&(idx<len(src)))
        active.append(mask+i);gaps.append(diff[mask]);prims.append(idx[mask])
        pos=c[mask]+D[mask]*distance[mask,None];hitpoints.append(pos)
        heights.append(pos[:,2]-t['pos'][mask,2])
    ids=np.concatenate(active);gaps=np.concatenate(gaps);x=np.concatenate(hitpoints);face=np.concatenate(prims).astype(np.int64);above=np.concatenate(heights)
    # Group repeated measurements only if the camera directions diverge AND rays hit the same 25 cm neighbourhood.
    a=inp[ids];cid=a['camera'];y=a['pos']
    dirs=x-centers[cid];dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    length=np.ceil((xyz.max(0)-bounds)/.25).astype(int)+4
    def confirm(points):
        seen=np.zeros(len(ids),bool);best=np.zeros(len(ids),np.int32)
        for off in (0.,.125):
            addr=np.floor((points-bounds+off)/.25).astype('i8')
            key=(addr[:,0]*length[1]+addr[:,1])*length[2]+addr[:,2]
            order=np.argsort(key);keys,indices,freq=np.unique(key[order],return_index=True,return_counts=True)
            for j in np.flatnonzero(freq>=2):
                sub=order[indices[j]:indices[j]+freq[j]]
                n=len(np.unique(cid[sub]))
                if n<2:continue
                best[sub]=np.maximum(best[sub],n)
                # For compact clusters, a farthest actual pair of directions is required.
                k=sub[np.argmin(dirs[sub]@dirs[sub[0]])]
                if np.min(dirs[sub]@dirs[k])<=np.cos(np.radians(5.)):seen[sub]=True
        return seen,best
    at_surface,ns=confirm(x);at_target,nt=confirm(y)
    confirmed=at_surface&at_target
    evidence=src[face];mat=m[face]
    totals={}
    for k,label in enumerate(info['kind']):
        g=a['kind']==k;infer=g&(evidence!=0);fg=confirmed&infer
        totals[label]=dict(rays=int((inp['kind']==k).sum()),early=int(g.sum()),source_counts={n:int(np.sum(g&(evidence==i)))for i,n in enumerate(EV)},
          inferred_or_fill=int(infer.sum()),repeated_intercept=int(np.sum(at_surface&infer)),repeated_target=int(np.sum(at_target&infer)),
          dual_view=int(fg.sum()),repeat_gt2m_vertical=int(np.sum((above>2.)&fg)),
          single_gt2m_vertical=int(np.sum((above>2.)&infer)),worst_m=float(np.max(gaps[infer],initial=0.)),confirmed_worst_m=float(np.max(gaps[fg],initial=0.)),
          affected_targets=int(len(np.unique(a['target'][fg&(a['target']>=0)]))),
          materials={MAT[j]:int(np.sum((mat==j)&fg))for j in np.unique(mat[fg])})
    np.savez(out/'hits.npz',index=ids,depth_gap=gaps,location=x,z_gap=above,face=face,source=evidence,material=mat,
        type=a['kind'],camera=cid,target=a['target'],surface_support=ns,endpoint_support=nt,confirmed=confirmed,endpoint=y,
        multiple_surface=at_surface,multiple_endpoint=at_target)
    summary=dict(site=site,mesh=reference,xyz_sha=digest(xyz),f_sha=digest(faces),observations=sha(data/'rays.json'),script=sha(__file__),
       total=len(inp),frames=len(centers),candidates=totals,flagged=int(np.sum((evidence!=0)&confirmed)),
       criterion='Stable 3x3 depth, margin max(0.30m,0.3% of distance). Preserve every earlier intersection, including isolated or observed ones. For corroboration, both 25cm hit and endpoint bins have multi-view support at 5 degrees. Inspect candidates before deciding.')
    save(out/'results.json',summary)
    print(site,len(inp),[(k,r['early'],r['inferred_or_fill'],r['dual_view'],r['repeat_gt2m_vertical']) for k,r in totals.items()])
    if p.parent==out:p.unlink()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('dest',type=Path);parser.add_argument('roster',nargs='+',choices=list(sites))
    parser.add_argument('--mesh',type=Path,default=P/'terrain/out');parser.add_argument('--rays',type=Path,default=P/'work/lines');args=parser.parse_args()
    for s in args.roster:run(s,args)
