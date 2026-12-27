"""Exercise a real roof reflection and a shared roof-wall wedge in the loaded Sionna scene.
Receiver pairs are geometric diagnostics chosen from the exported mesh. They are not measurements.
"""
from pathlib import Path
import os,sys,argparse,json,math,time,hashlib
import numpy as np
from rtmodel import FACETS,readmesh
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-18)
def geom(root,obj):
    m=json.loads((root/'manifest.json').read_bytes())
    r=next(x for x in m['objects']if x['id']==obj)
    a=np.memmap(root/'faces.bin',dtype=FACETS,mode='r',offset=r['face_start']*FACETS.itemsize,shape=(r['faces'],))
    v,f=readmesh(root/r['mesh']);v=v.astype('f8')
    p=v[f];g=a['group'];role=a['role']
    cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    normal=unit(cross);area=.5*np.linalg.norm(cross,axis=1)
    good=np.isin(role,[m['roles'].index(x)for x in ['roof','arch']])&(normal[:,2]>.2)
    slope=good&(normal[:,2]<.99995)
    tg=np.flatnonzero(slope)
    if not len(tg):raise ValueError((obj,'no truly sloped roof'))
    return m,r,a,v,f,p,g,normal,area,good,tg
def probes(root,obj):
    m,r,a,v,f,p,g,n,ar,good,tg=geom(root,obj)
    choices=[]
    # Select triangle interiors, away from the ridgeline and the numerical boundary of a face.
    side=np.roll(p,-1,axis=1)-p
    widths=2*ar/np.linalg.norm(side,axis=2).sum(1)
    score=widths*np.maximum(n[:,2],.1)
    seen=set()
    for k in tg[np.argsort(-score[tg])]:
        if g[k]in seen:continue
        seen.add(g[k]);tri=p[k]
        center=np.average(tri,axis=0,weights=np.linalg.norm(tri[:,[0,1,2]]-np.roll(tri,-1,axis=0),axis=1)[[1,2,0]])
        normal=n[k]
        t=unit(side[k,np.linalg.norm(side[k],axis=1).argmax()])
        distance=float(np.clip(widths[k]*6,1.55,7.5))
        choices.append(dict(test='specular',primitive=int(k),group=int(g[k]),target=center,
          tx=center+distance*(normal-.55*t),rx=center+distance*(normal+.55*t),axis=normal,inradius_m=widths[k],surface_normal=normal))
        if len(choices)>=12:break
    pairs=[]
    directed={(i,j):k for k,t in enumerate(f.tolist())for i,j in zip(t,t[1:]+t[:1])}
    if len(directed)!=3*len(f):raise ValueError('repeated directed edge')
    for k in np.flatnonzero(good):
        for i,j in zip(f[k],np.roll(f[k],-1)):
            if (j,i)not in directed:raise ValueError('an open roof boundary was exported')
            l=directed[(j,i)]
            if a['role'][l]not in [m['roles'].index(x)for x in ('wall','parapet','step')]:continue
            e=v[j]-v[i];L=np.linalg.norm(e);point=.5*(v[i]+v[j])
            if L<.35 or np.dot(n[l],p[k].mean(0)-point)>-1.e-5 or np.dot(n[k],p[l].mean(0)-point)>-1.e-5:continue
            if abs(np.dot(n[k],n[l]))>.94:continue
            pairs.append((float(L),int(k),int(l),int(i),int(j)))
    cases=[];seen=set()
    for length,k,l,i,j in sorted(pairs,reverse=True):
        if (g[k],g[l])in seen:continue
        seen.add((g[k],g[l]))
        # Point one test terminal above the roof and the other outside the wall.
        y=.5*(v[i]+v[j])
        out=n[l];up=n[k]
        t=unit(up-(up@out)*out)
        w=unit(out-(up@out)*up)
        size=float(np.clip(length*.7,1.75,5.0))
        for lift in (.9,.38,1.5):
            tx=y+size*unit(lift*up-w);rx=y+size*unit(lift*out-t)
            cases.append(dict(test='diffraction',primitive=k,wall_primitive=l,group=int(g[k]),wall=int(g[l]),edge=[i,j],edge_xyz=v[[i,j]],
             edge_m=length,target=y,tx=tx,rx=rx,surface_normal=up,wall_normal=out))
        if len(cases)>=24:break
    return choices,cases
def jsonready(a):
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,np.generic):return a.item()
    raise TypeError(type(a))
def test(scene,solver,tx,rx,tag,q,samples,seed,edge=False,split=None):
    from sionna.rt import InteractionType
    tx.position=q['tx'].tolist();rx.position=q['rx'].tolist()
    use=q['test']=='diffraction'
    t0=time.monotonic()
    path=solver(scene,max_depth=1,max_num_paths_per_src=1000000,samples_per_src=samples,synthetic_array=True,los=True,specular_reflection=True,diffuse_reflection=False,
                refraction=False,diffraction=use,edge_diffraction=edge,diffraction_lit_region=True,seed=seed)
    kind=InteractionType.DIFFRACTION if use else InteractionType.SPECULAR
    valid=path.valid.numpy().reshape(-1)
    if valid.size==0:return dict(pass_physics=False,paths=0,reason='no_path')
    I=path.interactions.numpy().reshape(-1);O=path.objects.numpy().reshape(-1);F=path.primitives.numpy().reshape(-1)
    xyz=path.vertices.numpy().reshape(-1,3);tau=path.tau.numpy().reshape(-1)
    real,imag=path.a;abs2=real.numpy().reshape(-1).astype(float)**2+imag.numpy().reshape(-1).astype(float)**2
    if not(len(valid)==len(I)==len(O)==len(xyz)==len(abs2)==len(tau)):raise ValueError('unexpected array layout')
    codes={int(scene.objects[k].object_id):k for k in ([tag]if isinstance(tag,str)else tag)}
    select=valid&(I==kind)&np.isin(O,list(codes))
    masks={}
    if split is not None:
        from scene_tools import scoped_mask
        s1=scoped_mask(scene,path,True,split).reshape(-1);s0=scoped_mask(scene,path,False,split).reshape(-1)
        if np.any(s1&s0)or np.any((s1|s0)!=valid):raise ValueError('leak in per-building masks')
        if np.any(select&(~s1 if use else ~s0)):raise ValueError('unattributed seam interaction')
        masks=dict(masked_diffraction_paths=int(s1.sum()),other_paths=int(s0.sum()))
    ids=np.flatnonzero(select)
    hit=[]
    for i in ids:
        d=float(np.linalg.norm(xyz[i]-q['target']))
        delay=float(tau[i])*299792458
        predicted=float(np.linalg.norm(q['tx']-q['target'])+np.linalg.norm(q['rx']-q['target']))
        if not(np.isfinite(abs2[i])and abs2[i]>0 and np.isfinite(d) and np.isfinite(delay)):continue
        hit.append(dict(id=codes[int(O[i])],primitive=int(F[i]),point=xyz[i],distance_to_target_m=d,delay_ns=float(tau[i])*1e9,length_error_m=abs(delay-predicted),
                   gain_db=float(10*math.log10(abs2[i])),type_code=int(I[i])))
    best=min(hit,key=lambda a:a['distance_to_target_m']) if hit else None
    # A positive interaction elsewhere on the same building never counts.
    ok=best is not None and best['distance_to_target_m']<.02 and best['length_error_m']<.02
    if ok and isinstance(tag,str):
        ok=best['primitive']in ([q['primitive'],q['wall_primitive']]if use else [q['primitive']])
    if ok and split is not None:
        with np.load(split/'topology/split_membership.npz')as f:
            parent_face=int(f[best['id']+'_face'][best['primitive']])
        best['parent_primitive']=parent_face
        ok=parent_face in ([q['primitive'],q['wall_primitive']]if use else [q['primitive']])
    return dict(pass_physics=ok,masks=masks,expected_interaction=int(kind),paths=int(valid.sum()),matching_object=int(len(ids)),positive=len(hit),best=best,
                los=bool(np.any((I==0)&valid)),samples=samples,seed=seed,free_edges=edge,seconds=time.monotonic()-t0)
def span_samples(base):
    # Probe full 3D illumination around each roof-wall wedge. Radii and edge station
    # are chosen before tracing. The axial offsets obey the Keller cone condition.
    choices=[]
    seen=set()
    params=[(.32,.42,.46,.4),(.68,.93,.28,-.4),(.50,.12,.65,0),(.5,2.6,.78,.26),(.5,.90,2.8,-.3)]
    for item in base:
        addr=tuple(item['edge'])
        if addr in seen:continue
        seen.add(addr)
        A,B=item['edge_xyz'];L=item['edge_m'];up=item['surface_normal'];out=item['wall_normal']
        e=unit(B-A)
        wall=unit(out-(out@up)*up)
        high=unit(up-(out@up)*out)
        distance=float(np.clip(1.5*L,1.25,3.5))
        for rank,(station,el1,el2,tilt)in enumerate(params):
            c=A+(B-A)*station
            front=c+distance*(unit(el1*up-wall)+tilt*e)
            back=c+.83*distance*(unit(el2*out-high)-tilt*e)
            q=dict(item,target=c,tx=front,rx=back,station=station,lifts=(el1,el2),skew=tilt,criterion='edge stations')
            choices.append((rank,-L,q))
    return [r[2]for r in sorted(choices,key=lambda x:x[:2])]

def visible(scene,proposals,fan=False):
    """Reject obstructed local links before asking the diffraction solver about them.
    Same scaling sequence and collision checks for every object, recorded in the proof.
    """
    import mitsuba as mi
    if len(proposals)==0:return [],dict(count=0)
    if fan:proposals=span_samples(proposals)
    checks=[]
    for scale in ([1.]if fan else [1.,.55,.30]):
        for i,q in enumerate(proposals):
            y=q['target']
            rec=dict(q,origin_index=i,scale=scale)
            for k in ('tx','rx'):rec[k]=y+scale*(q[k]-y)
            if min(np.linalg.norm(rec[k]-y)for k in ('tx','rx'))>=.65:checks.append(rec)
    if not fan and proposals[0]['test']=='diffraction':
        # Equal and opposite axial offsets keep the Fermat point at the requested midpoint.
        # Test illumination from the wall side as well as from the top.
        for q in list(checks):
            e=unit(q['edge_xyz'][1]-q['edge_xyz'][0])
            y=q['target']
            for skew,flip in ((.27,True),(-.2,False)):
                a=q['tx']-y;b=q['rx']-y
                p=q['tx']+skew*np.linalg.norm(a)*e
                t=q['rx']-skew*np.linalg.norm(b)*e
                checks.append(dict(q,tx=t if flip else p,rx=p if flip else t,skew=skew,reverse=flip))
    ends=np.array([[q['tx'],q['rx']]for q in checks])
    target=np.stack([q['target']for q in checks])
    d=target[:,None,:]-ends;distance=np.linalg.norm(d,axis=-1)
    fn=lambda x:np.ascontiguousarray(x.reshape(-1,3).T,dtype='f4')
    ray=mi.Ray3f(mi.Point3f(fn(ends)),mi.Vector3f(fn(d/distance[:,:,None])))
    hit=scene.mi_scene.ray_intersect_preliminary(ray)
    block=(hit.t.numpy().reshape(-1,2)<distance-.003)
    valid=~block.any(axis=1)
    good=[q for q,ok in zip(checks,valid)if ok]
    # Try one geometry for each edge before another lift at the same edge.
    def order(q):
        if q['test']!='diffraction':return (-q['scale'],q['origin_index'])
        return (-q['scale'],q['target'][2]<z_mid,q['origin_index']%3,'skew'in q,q['origin_index'])
    z_mid=np.percentile(target[:,2],50)
    if not fan:good.sort(key=order)
    info=dict(initial=len(proposals),count=len(checks),blocked=int((~valid).sum()),visible=len(good),original_visibility=valid[:len(proposals)],all_visibility=valid)
    return good,info

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('report',type=Path);ap.add_argument('objects',nargs='+')
    ap.add_argument('--samples',type=int,default=131072);ap.add_argument('--tries',type=int,default=5);ap.add_argument('--seeds',type=int,nargs='+',default=[42,73])
    ap.add_argument('--fan',action='store_true',help='Additional pre-defined angle sampling for eaves')
    args=ap.parse_args();root=args.root.resolve()
    import mitsuba as mi;mi.set_variant(os.environ.get('P12_RT_BACKEND','llvm_ad_mono_polarized'))
    import drjit as dr;dr.set_thread_count(4)
    from sionna.rt import load_scene,PathSolver,PlanarArray,Transmitter,Receiver
    import importlib.metadata
    md=json.loads((root/'manifest.json').read_bytes())
    scene=load_scene(str(root/'scene.xml'),merge_shapes=False)
    scene.frequency=3.5e9
    scene.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    tx=Transmitter('test_tx',[0.,0.,1.]);rx=Receiver('test_rx',[0.,1.,1.])
    scene.add(tx);scene.add(rx)
    solver=PathSolver()
    result=dict(version=importlib.metadata.version('sionna-rt'),site=md['site'],scope=md['export_scope'],variant=mi.variant(),frequency_hz=3.5e9,
       config=dict(fan=args.fan,max_num_paths_per_src=1000000,edge_diffraction=False,merge_shapes=False,diffraction_lit_region=True,refraction=False,max_depth=1,array='isotropic V 1x1'),
       note='Designed geometric probes on exported roof/wall triangles. Each target must have a finite nonzero path with the expected type, shape and face within 2 cm of location and geometric path length. This is not a propagation measurement.',
       objects={},manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    success=True
    for tag in args.objects:
        checks=[]
        for group,proposals in zip(('specular','diffraction'),probes(root,tag)):
            ls=[];status=False
            proposals,visibility=visible(scene,proposals,fan=args.fan and group=='diffraction')
            print(tag,group,'unobstructed',visibility.get('visible',0),'of',visibility['count'],flush=True)
            for i,q in enumerate(proposals[:args.tries]):
                out=[]
                for seed in args.seeds:
                    hit=test(scene,solver,tx,rx,tag,q,args.samples,seed)
                    print(tag,group,i,seed,hit['pass_physics'],hit['paths'],str(hit.get('best'))[:260],flush=True)
                    out.append(hit)
                    if not hit['pass_physics']:break
                ls.append(dict(probe=q,results=out))
                if all(r['pass_physics']for r in out)and len(out)==len(args.seeds):status=True;break
            checks.append(dict(type=group,pass_physics=status,attempts=ls,geometric_visibility=visibility))
            success=success and status
        result['objects'][tag]=checks
        result['passed']=success;args.report.write_text(json.dumps(result,default=jsonready,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    if not success:sys.exit(4)
if __name__=='__main__':main()
