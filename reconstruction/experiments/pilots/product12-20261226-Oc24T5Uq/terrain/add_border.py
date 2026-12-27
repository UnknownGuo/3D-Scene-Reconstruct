"""Extend only sides exceeded by registered object bounds. Existing geometry is immutable."""
from sources import *
from sampler import Terrain
from mesh import topology,verify
from exchange import read,put
import argparse,shutil
def materialized(x):
    H,W=x.shape[:2]
    lo=np.full((H+1,W+1),np.inf,'f');hi=np.full_like(lo,-np.inf)
    bits=np.zeros(lo.shape+(4,),bool)
    specs=[(0,0),(0,1),(1,1),(1,0)]
    for k,(dy,dx) in enumerate(specs):
        sl=np.s_[dy:H+dy,dx:W+dx]
        lo[sl]=np.minimum(lo[sl],x[...,k]);hi[sl]=np.maximum(hi[sl],x[...,k])
    for k,(dy,dx) in enumerate(specs):
        sl=np.s_[dy:H+dy,dx:W+dx]
        assert ((lo[sl]==x[...,k])|(hi[sl]==x[...,k])).all()
        bits[sl][...,(k+2)%4]=hi[sl]!=lo[sl]
        bits[sl][...,(k+2)%4]&=hi[sl]==x[...,k]
    return lo,hi,bits
def extend(x,pads):
    a,b,c,d=pads
    # Copy the two heights of each exposed edge in the outward normal direction.
    sections=[x]
    if a:sections.insert(0,np.repeat(x[:,0:1,:][:,:,[0,0,3,3]],a,axis=1))
    if c:sections.append(np.repeat(x[:,-1:,:][:,:,[1,1,2,2]],c,axis=1))
    y=np.concatenate(sections,axis=1)
    sections=[y]
    if b:sections.insert(0,np.repeat(y[:1,:,[0,1,1,0]],b,axis=0))
    if d:sections.append(np.repeat(y[-1:,:,[3,2,2,3]],d,axis=0))
    return np.concatenate(sections,axis=0)
def process(site,inputbase,outputbase,manifest):
    t=Terrain(site,inputbase/'out');d=outputbase/'out'/site;d.mkdir(parents=True,exist_ok=True)
    ready=d/'ready.json';ready.unlink(missing_ok=True)
    source=inputbase/'out'/site/'Terrain.npz'
    assert t.version==sha(source)
    md=load(manifest);domain=np.array(t.bounds);decl=np.array(md['terrain']['bbox_m'])[:,:2].ravel()
    assert np.allclose(domain,decl,atol=1.e-5,rtol=0)
    ids=[k for k in md['entities'] if k!='Terrain'];boxes=np.array([md['entities'][k]['bbox_m'] for k in ids])
    extra=np.c_[domain[:2]-boxes[:,0,:2],boxes[:,1,:2]-domain[2:]]
    assert np.isfinite(extra).all()
    excess=extra.max(0,initial=0.)
    pads=np.where(excess>1.e-5,np.maximum(2,np.ceil(excess/t.step).astype('i')),0)
    assert pads.max(initial=0)<=20
    a,b,c,dn=pads;H,W=t.shape
    st=np.s_[b:H+b,a:W+a]
    extension=np.array([a,b,c,dn])*.5;bounds=domain+extension*[-1,-1,1,1]
    report=dict(site=site,prior=t.version,roster=manifest,roster_sha=sha(manifest),source_bounds_m=t.bounds,final_bounds_m=bounds,
                order=['low_x','low_y','high_x','high_y'],excess_m=excess,additional_cells_per_side=pads,
                previous_horizontal_m2=H*W*.25,new_horizontal_m2=((H+b+dn)*(W+a+c)-H*W)*.25,
                overhangs={k:np.maximum(0.,z) for k,z in zip(ids,extra) if (z>1e-5).any()},
                new_overhangs=sum(int((z-extension>1e-5).any())for z in extra),
                source_center_delta_m=0.,prior_top_faces_unchanged=True,prior_risers_unchanged=True)
    assert not report['new_overhangs']
    if not pads.any():
        for name in ['out/'+site+'/Terrain.npz','sample/'+site+'.npz','qa/'+site+'.npz','qa/'+site+'.json','out/'+site+'/ready.json']:
            p=outputbase/name
            shutil.copyfile(inputbase/name,p)
        assert sha(outputbase/'out'/site/'Terrain.npz')==t.version
        report.update(sha256=t.version,new_faces=0,new_top_faces=0,new_riser_faces=0)
    else:
        p=read(source,coded=True)
        X=extend(t.z,pads)
        m=np.pad(t.mat,((b,dn),(a,c)),mode='edge')
        e=np.full(m.shape,EV.index('placeholder'),'u1');e[st]=t.ev
        g=np.full(m.shape,13,'i');g[st]=t.group
        z=.5*(X[...,0]+X[...,2]);w=(m==MAT.index('water')).astype('i')
        v,f,mat,ev,gp,corners,ev2=topology(z,w,e,m,g,bounds[:2],precomputed=materialized(X))
        assert np.array_equal(X,corners) and np.array_equal(corners[st],t.z)
        assert np.array_equal(ev2[st],t.ev) and np.array_equal(m[st],t.mat) and np.array_equal(g[st],t.group)
        n=2*z.size;prev=2*H*W
        sides=v[f[n:]]
        midpoint=sides[:,:,:2].mean(1)
        prior=((midpoint>domain[:2])&(midpoint<domain[2:])).all(1)
        # The mesh builder emits vertical strips in row-major order. All retained
        # triangles, corner coordinates, edge incidences, attributes and direction must match.
        assert np.array_equal(sides[prior],p['v'][p['f'][prev:]])
        for array,key in [(mat,'mat'),(ev,'evidence'),(gp,'groups')]:
            assert np.array_equal(array[n:][prior],p[key][prev:])
            assert np.array_equal(array[:n].reshape(*z.shape,2)[st].ravel(),p[key][:prev])
        added=(g==13)
        assert (ev2[added]==2).all() and (ev[n:][~prior]==2).all()
        assert np.count_nonzero(added)*.25==report['new_horizontal_m2']
        gp[n:][~prior]=13
        checks=verify(v,f,bounds,n)
        for keys,arr,name in [(EV,ev,'evidence'),(MAT,mat,'materials')]:checks[name]={k:int(n0)for k,n0 in zip(keys,np.bincount(arr,minlength=len(keys)))if n0}
        checks.update(riser_terrain=int((gp==10).sum()),riser_bank=int((gp==11).sum()),riser_extension=int((~prior).sum()))
        report.update(new_faces=int(len(f)-len(p['f'])),new_top_faces=int(n-prev),new_riser_faces=int((~prior).sum()),outside_water_material_m2=float(.25*(added&(w>0)).sum()))
        assert report['new_faces']==report['new_top_faces']+report['new_riser_faces']
        info=p['meta'];info.update(bounds=bounds,topology=checks,border=dict(report));info['group_names']['13']='placeholder_outer_extension'
        info['method']+=' + normal continuation beyond original metric bounds; only registered overhang sides, group 13'
        out=put(outputbase/'out',site,'Terrain','terrain',v,f,np.asarray(MAT)[mat],np.asarray(EV)[ev],gp,meta=info)
        report['sha256']=sha(out)
        np.savez(outputbase/'sample'/(site+'.npz'),bounds=bounds,corners=X,step=.5,m=m,e=ev2,g=g,materials=MAT,evidence=EV,terrain_sha=report['sha256'])
        raw=np.load(inputbase/'qa'/(site+'.npz'));w[st]=raw['water']
        np.savez_compressed(outputbase/'qa'/(site+'.npz'),z=z,group=g,water=w,evidence=ev2,mat=m,extension=added)
        dump(outputbase/'qa'/(site+'.json'),dict(sha256=report['sha256'],checks=checks,border=report))
        dump(ready,dict(site=site,sha256=report['sha256'],kind='terrain',objects=1,count=1,topology=checks,version='with-outer-band'))
    after=Terrain(site,outputbase/'out')
    assert after.version==report['sha256'] and np.array_equal(after.z[st],t.z)
    print(site,excess,pads,len(report['overhangs']),report['new_horizontal_m2'],report['new_faces'],flush=True)
    return report
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='v4e');parser.add_argument('--dest',default='border4e')
    parser.add_argument('--roster',default='v3');a=parser.parse_args()
    src=O if a.input=='deployed' else O/a.input
    dest=O/a.dest;roster=P/'outputs'/a.roster
    assert (src.parent==O or src==O) and dest.parent==O and dest.name.startswith('border')and dest!=src and roster.parent==P/'outputs'
    for q in ['sample','qa','out']:(dest/q).mkdir(exist_ok=True,parents=True)
    rows={s:process(s,src,dest,roster/'stage1'/s/'rt/manifest.json')for s in os.environ['SITES'].split()}
    dump(dest/'qa'/'border.json',rows)
    print('added horizontal',sum(x['new_horizontal_m2']for x in rows.values()),'entities',sum(len(x['overhangs'])for x in rows.values()))
if __name__=='__main__':main()
