"""Original paired predictions vs. the reopened linked layer, per fixed ray, full cohort."""
from policy import *
from topology_base import *
from pixelcheck import render,rays
import registered as rg,views
def inspect(s):
    path=O/'scenes'/s;ctrl=control(s)
    d=O/'coverage'/s;d.mkdir(parents=True,exist_ok=True);records=[]
    inv=load('inventory.json');cam=rg.Cameras();spec=load(path/'layout.json')
    with np.load(path/'native.npz')as ar:
        for k,r in ctrl.items():
            if r['trial_status']!='measured':continue
            dest=d/(k+'.json')
            if dest.exists():records.append(load(dest));continue
            c=inv[k]
            p=W/r['evidence'];src=combine(units(p));dst=combine({u:tuple(ar[u+'_'+e]for e in ('v','f','id')) for u in spec['created'] if u.startswith(k+'.joint.')})
            ref=load(p/'views.json')['summary'];now=load(O/'fit'/s/k/'linked/views.json')['summary']
            result={role:Counter()for role in ROLES};rows=[]
            for f in cam.rows(c):
                camera,_=views.read(f);y,x,z,_=rays(c,camera)
                a,b=[abs(render(camera,*q)[0][y,x]-z) for q in [src,dst]]
                aa=np.isfinite(a);bb=np.isfinite(b)
                stats=dict(n=len(z),prior=int(aa.sum()),after=int(bb.sum()),retained=int((aa&bb).sum()),lost=int((aa&~bb).sum()),gained=int((~aa&bb).sum()))
                for n in CUTS:
                    old=a<=n/100;new=b<=n/100
                    for field,t in [('a',old),('b',new),('bad',old&~new),('fixed',new&~old)]:stats[field+str(n)]=int(t.sum())
                rows.append(dict(camera=f['raw'],role=f['role'],**stats));result[f['role']].update(stats)
            for role,t in result.items():
                if not t['n']:continue
                for label,metrics,hits in [('a',ref[role]['new'],t['prior']),('b',now[role]['joint'],t['after'])]:
                    need(t['n']==metrics['n']and hits==metrics['hits'] and all(t[label+str(n)]==metrics['within'+str(n)]for n in CUTS),('native fixed ray drift',s,k,role))
                need(t['lost']+t['retained']==t['prior'] and t['gained']+t['retained']==t['after'],'lost coverage')
            row=dict(site=s,id=k,**result);records.append(row);save(dest,row);save(d/(k+'.frames.json'),rows)
            print(s,k,result['review']['lost'],result['review']['gained'])
    save(d/'receipts.json',cam.receipts);save(d.with_suffix('.json'),records)
if __name__=='__main__':inspect(os.environ['SITE'])
