"""Check a nominated open arcade in the two exported versions against fixed coarse supports.
The nomination and camera placement are QA only, never read by the reconstruction code.
"""
from core import *
from rtmodel import readmesh
import argparse,sys
sys.path.insert(0,str(P/'terrain'))
from sampler import Terrain
import mitsuba as mi
mi.set_variant(os.environ.get('P12_RT_BACKEND','llvm_ad_mono_polarized'))
import drjit as dr;dr.set_thread_count(3)
def choose(src,key):
    rows=load(src/'raw.json')['objects'];selected={q['name']:q for q in rows if q['name'].startswith(key+'.')and any(k.startswith('01')for k in q['layers'])}
    cols=[]
    with np.load(src/'raw.npz')as f:
        for name,q in selected.items():
            v=f[q['key']+'_v'].astype(float)
            if 'pillar'in name:cols.append(v)
            if name.endswith('.wall'):wall=v
    req(len(cols)>=2,'no source columns')
    return cols,wall
def unit(d):
    return d/np.linalg.norm(d)
def probe(src,ref,bid):
    c,w=choose(src,bid)
    xy=np.array([.5*(a[:,:2].max(0)+a[:,:2].min(0))for a in c])
    center=xy.mean(0)
    axis=np.linalg.svd(xy-center,full_matrices=False)[2][0]
    normal=np.array([-axis[1],axis[0]])
    if (center-w[:,:2].mean(0))@normal<0:normal=-normal
    d=float((center@normal)-(w[:,:2]@normal).max())
    req(d>.35,'no clearance interval')
    order=np.argsort(xy@axis);xy=xy[order]
    r=[np.max(abs((c[k][:,:2]-xy[i])@axis)) for i,k in enumerate(order)]
    # Doorway points are centred in the clear band between column bounds, not inferred from the novel shell.
    q=[]
    for i in range(len(xy)-1):
        a=xy[i]+axis*r[i];b=xy[i+1]-axis*r[i+1]
        for t in [.15,.325,.5,.675,.85]:q.append(a+t*(b-a))
    p=np.array(q)
    x1=p+normal*.78;x2=p-normal*(d-.16)
    t=np.linspace(0,1,21)
    x=x1[:,None,:]+(x2-x1)[:,None]*t[:,None];floor=ref(x)
    req(np.isfinite(floor).all(),'arcade beyond terrain')
    z=ref(p)+2.
    return dict(start=np.c_[x1,z],end=np.c_[x2,z],posts_xy=xy,post_top=np.array([c[k][:,2].max()for k in order]),post_foot=ref(xy),target_xy=p,ground=ref(p),
                minimum_sampled_above_m=float(np.min(z[:,None]-floor)),inset_m=d,width_m=np.diff(xy@axis)-r[:-1]-np.asarray(r[1:]))
def run(root,src,terrain,site,key,out):
    from sionna.rt import load_scene
    ref=Terrain(site,terrain);control=probe(src,ref,key)
    rows=[]
    for n in (1,2):
        rt=root/('stage'+str(n))/site/'rt';md=load(rt/'manifest.json')
        req(md['entities']['Terrain']['source_hash']==ref.version,'wrong ground for arcade')
        s=load_scene(str(rt/'scene.xml'),merge_shapes=False)
        def cast(p,q):
            D=q-p;L=np.linalg.norm(D,axis=1);D=D/L[:,None]
            ray=mi.Ray3f(mi.Point3f(p.T.astype('f4').copy()),mi.Vector3f(D.T.astype('f4').copy()))
            hit=s.mi_scene.ray_intersect_preliminary(ray);h=hit.t.numpy().copy()
            return h,L
        z=control['ground'];npts=len(z)
        t,l=cast(control['start'],control['end'])
        unblocked=(t>l-.005)
        head=np.c_[control['target_xy'],z+.2];roof,_=cast(head,head+[0.,0.,4.])
        reach=roof+.2
        # Positive control through the centre of each expected solid column.
        base=np.c_[control['posts_xy'],control['post_foot']+2.]
        outward=unit((control['start']-control['end'])[0]);a=base+outward*.5
        pc,pcl=cast(a,base-outward*.5)
        row=dict(stage=n,manifest=sha(rt/'manifest.json'),n=npts,path_clear=int(unblocked.sum()),path_blocked=int((~unblocked).sum()),solid_column_controls=int((pc<pcl).sum()),
            top_covered=int(np.isfinite(reach).sum()),min_underside_m=float(np.min(reach))if np.isfinite(reach).any()else None,
            min_margin_m=float(np.min(t-l))if np.isfinite(t).any()else None,post_count=len(base),mesh=md['entities'][key]['source_hash'])
        row['passed']=bool(unblocked.all()and (pc<pcl).all()and np.all(np.isfinite(reach)&(reach>2.)))
        print(site,key,row,flush=True)
        rows.append(row)
    save(out,dict(site=site,id=key,source=sha(src/'raw.npz'),terrain=ref.version,control=control,physical_scenes=rows,
         method='Each pair of source columns defines five independent points at 2 m above the projected column line. Full scene cast inward to 16 cm before the original rear wall. Each column must still block its positive control. Overhead vertical rays must hit the underside above 2 m.',passed=all(r['passed']for r in rows)))
    if not all(r['passed']for r in rows):raise SystemExit(4)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('root','source','terrain'):ap.add_argument(key,type=Path)
    ap.add_argument('site');ap.add_argument('building');ap.add_argument('out',type=Path)
    a=ap.parse_args();run(a.root,a.source,a.terrain,a.site,a.building,a.out)
