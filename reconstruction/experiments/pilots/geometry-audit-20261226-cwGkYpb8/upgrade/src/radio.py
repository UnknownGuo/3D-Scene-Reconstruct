"""CPU-only Sionna interchange tests. No diffraction solver or propagation calls.
Don't cross a parent or a material interface. Only exact same-object seam
coordinates can weld. Reject nonmanifold or reversed seams on the joined shell.
"""
from foundation import *
from smoke_export import export
from collections import defaultdict
from assessment import table
import subprocess
W=Path(os.environ['W']);dest=Path(os.environ['U'])/'results'/'radio'
def summarize(items):
    edge=defaultdict(list);topo=defaultdict(list)
    for uid,(v,f,r) in items.items():
        n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]).astype(float);L=np.linalg.norm(n,axis=1)
        need(np.all(L>0),'degenerate face')
        n/=L[:,None]
        for i,face in enumerate(f):
            for a,b in zip(face,[face[1],face[2],face[0]]):
                x,y=tuple(map(float,v[a])),tuple(map(float,v[b]));p=r['parent']
                key=(p,min(x,y),max(x,y));edge[key].append((uid,r['material_proxy'],int(x<y),n[i]))
                topo[uid,min(a,b),max(a,b)].append(i)
    total=0;breaks=0;mats=0;angles=0;bad=0;crease=0
    for q in edge.values():
        if len(q)!=2:continue
        left,right=q
        if left[2]==right[2]:bad+=1
        acute=left[3]@right[3]<np.cos(np.radians(15.))
        if acute:crease+=1
        if left[0]!=right[0]:
            total+=1;angles+=int(acute)
            if left[1]!=right[1]:mats+=1
            else:breaks+=1
    return dict(objects=len(items),triangles=sum(len(t[1]) for t in items.values()),free_edges=sum(len(q)==1 for q in topo.values()),
        nonmanifold_edges=sum(len(q)>2 for q in topo.values()),duplicate_interfaces=sum(len(q)>2 for q in edge.values()),inconsistent_directions=bad,
        disconnected_same_material=breaks,material_boundaries=mats,crease_pairs_15deg=crease,disconnected_creases=angles,split_pairs=total)
def weld(items):
    out={};face_source={}
    keys=sorted({m['parent']for v,f,m in items.values()})
    for p in keys:
        parts=[(n,v,f,r) for n,(v,f,r) in items.items() if r['parent']==p and r['role']in ('wall','roof') and n.endswith(('_wall','_roof'))]
        need(len(parts)==2,'ambiguous shell')
        roles={t[-1]['material_proxy']for t in parts}
        if len(roles)!=1:continue
        # Exact join across components only. Never round coordinates.
        n0,v0,f0,r0=parts[0];n1,v1,f1,r1=parts[1]
        q={tuple(x):i for i,x in enumerate(v0)}
        need(len(q)==len(v0) and len(set(map(tuple,v1)))==len(v1),'ambiguous vertices')
        m=[];extra=[]
        for pt in v1:
            if tuple(pt)in q:m.append(q[tuple(pt)])
            else:m.append(len(v0)+len(extra));extra.append(pt)
        vv=np.vstack([v0,np.asarray(extra,dtype=v0.dtype).reshape(-1,3)])
        ff=np.vstack([f0,np.asarray(m,dtype='i')[f1]]).astype('i')
        need(np.array_equal(vv[ff],np.vstack([v0[f0],v1[f1]])),'moved triangle')
        key=p+'_shell';out[key]=(vv,ff,dict(r0,role='shell',uid=key));face_source[key]=[
            dict(from_id=n0,start=0,end=len(f0),source=r0['source']),dict(from_id=n1,start=len(f0),end=len(ff),source=r1['source'])]
        a=summarize({key:out[key]})
        need(not any(a[n]for n in ['free_edges','nonmanifold_edges','duplicate_interfaces','inconsistent_directions']),'unsafe join')
    removed={r['from_id']for q in face_source.values()for r in q}
    for key,v in items.items():
        if key not in removed:out[key]=v;face_source[key]=[dict(from_id=key,start=0,end=len(v[1]),source=v[2]['source'])]
    return out,face_source
def run():
    dest.mkdir(exist_ok=True);rows=[];folders=[]
    for d in sorted((W/'products/phase1/rt_sample').iterdir()):
        a=load(d/'manifest.json');need(a['geometry_hash']==digest(d/'geometry.npz'),'archive modified')
        with np.load(d/'geometry.npz')as z:o={u:(z[u+'_v'],z[u+'_f'],m) for u,m in a['objects'].items()}
        need(all(r['source']=='inferred' for _,_,r in o.values()),'unknown provenance')
        v,ledger=weld(o)
        for name,b in [('original',o),('joined',v)]:
            p=dest/d.name/name
            export(p,b,'development-only topology check from '+a['geometry_hash'],a['add_offset_m'])
            save(p/'provenance.json',ledger if name=='joined'else {k:[dict(from_id=k,start=0,end=len(t[1]),source=t[2]['source'])]for k,t in o.items()})
            rows.append(dict(site=d.name,variant=name,**summarize(b)));folders.append(p)
    subprocess.run([os.environ['SIONNA_PY'],W/'src/smoke_load.py',*folders],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''))
    for p,r in zip(folders,rows):
        check=load(p/'load_check.json')
        need(check['triangles']==r['triangles'] and check['exact_faces'] and check['exact_positions'] and check['solver_calls']==0,'readback drift')
        r.update(sionna=check['sionna'],reopened=True)
    save(dest/'summary.json',rows);table(dest/'summary.csv',rows);print(rows)
if __name__=='__main__':run()
