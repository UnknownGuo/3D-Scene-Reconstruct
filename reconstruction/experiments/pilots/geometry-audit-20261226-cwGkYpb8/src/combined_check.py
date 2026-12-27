"""Independent rerasterization of jointly selected geometries. Iterate every
protected object in changed sites, all physically close neighbours and actual targets."""
from topology_base import *
from neighbours import affected
from assembly2 import locked
import registered as rg,views
from pixelcheck import render,rays,measures
import time
def run():
    s=os.environ['SITE'];validate_checkpoint(s);binding=locked(P2)
    state=load(P2/'assessment'/s/'state.json');selected=state['selected']
    inv=load('inventory.json');ctrl,old,sc=scene11(s,bundles('.'))
    after={k:combine(read_parts(P2/v['artifact'])) for k,v in selected.items()}
    before={k:combine(v) for k,v in old.items()}
    out=P2/'analysis/joint'/s;out.mkdir(exist_ok=True,parents=True)
    evidence={};t=time.monotonic()
    if selected:
        cams=rg.Cameras()
        polys={k:sh.from_geojson(inv[k]['roof'])for k in ctrl}
        new={k:sh.from_geojson(a['polygon'])for k,a in selected.items()}
        for k,r in ctrl.items():
            protected=r['high_group']=='high'
            if not(protected or k in selected or any(q.distance(polys[k])<6. or polys[j].distance(polys[k])<6. for j,q in new.items())):continue
            c=inv[k];frames=cams.rows(c);samples=[]
            for row in frames:
                cam,_=views.read(row)
                y,x,z,_=rays(c,cam)
                prior=render(cam,*before[k])[0][y,x]
                trial=render(cam,*after[k])[0][y,x] if k in after else prior.copy()
                g=dict(original=measures(abs(prior-z)),updated=measures(abs(trial-z)));visible=[]
                # Test every changed pair together. For previously missed
                # target samples an occluder cannot supply a target hit.
                masked0=prior.copy();masked1=trial.copy()
                for j in selected:
                    if j==k or not(affected(cam,before[j])or affected(cam,after[j])):continue
                    a=render(cam,*before[j])[0][y,x];b=render(cam,*after[j])[0][y,x]
                    masked0=np.where(np.isfinite(prior),np.minimum(masked0,a),np.inf)
                    masked1=np.where(np.isfinite(trial),np.minimum(masked1,b),np.inf)
                    if np.any(np.isfinite(a)|np.isfinite(b)):visible.append(j)
                g.update(old_merged=measures(abs(masked0-z)),new_merged=measures(abs(masked1-z)))
                samples.append(dict(name=row['raw'],role=row['role'],n=len(z),projected=visible,scores=g))
            received=rg.collapse(samples);control0=load(P2/'assessment'/s/(k+'.json'))['cameras']
            delta={};fail=[]
            for role in ROLES:
                if control0[role]['review11']is None:
                    need(not received[role],'invalid missing group');continue
                need(received[role]['original']==control0[role]['review11'] and received[role]['updated']==control0[role]['review13'],'fixed samples differ')
                for h in CUTS:
                    key='within'+str(h);nam=role+'_'+str(h)
                    delta[nam]=received[role]['new_merged'][key]-received[role]['old_merged'][key]
                    if delta[nam]<0:fail.append(nam)
            evidence[k]=dict(protected=protected,applied=k in after,frames=len(samples),delta=delta,failed=fail)
            save(out/(k+'.json'),dict(checks=received,frames=samples))
            if fail or k in after:print('joint',s,k,fail,delta,flush=True)
        save(out/'consumed.json',cams.receipts)
    save(out/'result.json',dict(locked=binding,records=evidence))
    print('JOINT',s,len(evidence),round(time.monotonic()-t,1),flush=True)
    need(not any(r['failed']for r in evidence.values()),'adverse occlusions')
if __name__=='__main__':run()
