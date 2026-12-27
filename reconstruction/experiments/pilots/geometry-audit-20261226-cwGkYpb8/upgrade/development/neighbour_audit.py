from combined_check import *
from policy import O
def main(s):
    validate_checkpoint(s);lock=locked(P2)
    path=O/'scenes'/s;spec=load(path/'layout.json')
    ctrl,old,sc=scene11(s,bundles('.'))
    after={}
    for k in spec['highlight']:
        with np.load(path/'native.npz')as ar:
            parts={u.split('.')[-1]:tuple(ar[u+'_'+e] for e in ('v','f','id')) for u in spec['created'] if u.startswith(k+'.joint.')}
        after[k]=combine(parts)
        sc.put(k,tris_of(parts))
    inv=load('inventory.json');foot={k:sh.from_geojson(inv[k]['roof']) for k in ctrl}
    cams=rg.Cameras();out=O/'neighbours'/s;out.mkdir(parents=True,exist_ok=True);result={}
    before={k:combine(v)for k,v in old.items()}
    for k,r in ctrl.items():
        prot=r['high_group']=='high'
        if not(prot or any(foot[k].distance(foot[j])<6. for j in after)):continue
        c=inv[k];samples=[];stat={l:Counter()for l in ROLES}
        for row in cams.rows(c):
            cam,_=views.read(row);y,x,z,_=rays(c,cam)
            a=render(cam,*before[k])[0][y,x];b=render(cam,*after[k])[0][y,x] if k in after else a
            ma=a.copy();mb=b.copy();visible=[]
            for j in after:
                if j==k or not(affected(cam,before[j])or affected(cam,after[j])):continue
                d=render(cam,*before[j])[0][y,x];e=render(cam,*after[j])[0][y,x]
                ma=np.where(np.isfinite(a),np.minimum(ma,d),np.inf)
                mb=np.where(np.isfinite(b),np.minimum(mb,e),np.inf)
                if np.any(np.isfinite(d)|np.isfinite(e)):visible.append(j)
            g={l:measures(abs(t-z))for l,t in [('original',a),('updated',b),('old_merged',ma),('new_merged',mb)]}
            lost=int((np.isfinite(a)&~np.isfinite(b)).sum());regained=int((np.isfinite(b)&~np.isfinite(a)).sum())
            stat[row['role']].update(lost=lost,regained=regained)
            samples.append(dict(name=row['raw'],role=row['role'],n=len(z),scores=g,projected=visible,lost=lost,regained=regained))
        received=rg.collapse(samples);control0=load(P2/'assessment'/s/(k+'.json'))['cameras']
        fail=[];delta={}
        for role in ROLES:
            if control0[role]['review11']is None:
                need(not received[role],'unexpected group');continue
            t=received[role];need(t['original']==control0[role]['review11'],'fixed ray mismatch')
            if k in after:need(t['updated']==load(O/'fit'/s/k/'linked/views.json')['summary'][role]['joint'],'native mismatch')
            for h in CUTS:
                col='within'+str(h);key=role+'_'+str(h)
                delta[key]=t['new_merged'][col]-t['old_merged'][col]
                if delta[key]<0:fail.append(key)
        result[k]=dict(protected=prot,applied=k in after,frames=len(samples),delta=delta,failed=fail,coverage=stat)
        save(out/(k+'.json'),dict(checks=received,frames=samples))
        if fail or k in after:print(s,k,delta,stat,flush=True)
    save(out/'audit.json',dict(locked=lock,records=result,receipts=cams.receipts))
    print('neighbours',s,len(result),sum(q['protected'] for q in result.values()),sum(bool(q['failed'])for q in result.values()))
if __name__=='__main__':main(os.environ['SITE'])
