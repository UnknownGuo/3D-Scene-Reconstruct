"""Read fresh corroboration at old and new sites. A missed detection alone is not an empty road."""
from clockwork import *
from common import Scene,base
from collections import Counter
import vehicles2 as detector
from vehicles2 import unpack
from revisit import stamp
def match(q,t):
    gi=t['gi'];cam=cams[str(gi)];x,y=q['xy'];a,b,_,_=t['rect']
    h=min(q['size'][2]*.86,2.6)
    coords=[[x,y,q['z']+z]for z in [0,h/2,h]]
    uv,z=proj(coords,cam)
    data=get(V/'cache/crops'/(t['name']+'.json'));r=receipt(gi)
    assert (data['source'],data['gi'],data['mode'],data['config'],data['crop'])==(r['source_sha256'],gi,'native',meta['config_sha256'],t['rect'])
    hits=[]
    for j,k in enumerate(data['det']):
        m=k['mask']
        if not m:continue
        mask=unpack(m);assert mask.sum()==m['pixels']
        u,v=(uv-[a,b]-[m['x'],m['y']]).astype(int).T
        ok=(u>=0)&(v>=0)&(u<m['w'])&(v<m['h'])
        idx=np.flatnonzero(ok)
        good=idx[mask[v[ok],u[ok]]>0]
        if len(good):hits.append((j,good.tolist()))
    return dict(gi=gi,name=t['name'],delay=t['delay'],count=len(data['det']),hits=hits,cos=t['cos'])
def recheck():
    root=V/'area/revisit';tasks=get(root/'tasks.json');targets=get(root/'targets.json')
    all0=[];counts=Counter()
    for key,q in targets.items():
        out=[match(q,t)for t in tasks if t['cell']==key]
        hits=[r for r in out if any(2 in x[1] or 1 in x[1] for x in r['hits'])]
        local=[r for r in hits if r['delay']>=40]
        flag='no_frame' if not out else 'seen_later' if local else 'same_time' if hits else 'uncorroborated'
        note=dict(id=key,n=len(out),confirmed=len(hits),across=len(local),retired=q['retired'],result=flag,observations=out)
        all0.append(note)
        counts[('lost_' if q['retired'] else 'in_')+flag]+=1
    dump(root/'evidence.json',all0);print('recheck',len(all0),counts)
    a=get(V/'review/assembledA/original/vehicles.json')
    for r in all0:
        if r['retired'] or r['confirmed'] or not r['n']: continue
        q=next(x for x in a if x['id']==r['id'])
        print(r['id'],r['n'],q['count'],q['occupancy']['raised'],q['occupancy']['clear'],q['source_vehicle'],q['presence'],q['epochs'])
if __name__=='__main__':recheck()
