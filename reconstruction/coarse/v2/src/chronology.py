"""Look for contradicting free and occupied observations in the time series.
All projection is through the verified rectified training cameras and depth maps."""
from clockwork import *
from common import Scene,base
from vehicles2 import timestamp
from cars import rot
from sight import depth
from collections import Counter
import time
def epoch_count(frames):
    if not frames:return 0
    t=np.sort([timestamp(k) for k in frames])
    return int(1+np.sum(np.diff(t)>40))
def inspect(source='both'):
    tm=time.time();s=Scene();g,d=base(s);root=V/'area'
    fp=root/(source+'-candidates.json');raw=get(fp)
    rows=raw['candidates']
    points=[];scale=[]
    xy=np.array([[a,b] for a in [-.27,-.13,0,.13,.27] for b in [-.27,0,.27]])
    for q in rows:
        pts=q['xy']+xy*q['size'][:2]@rot(np.deg2rad(q['yaw']))
        z=g.bilinear(d['terrain'],pts)
        points.append(np.c_[pts,z]);scale.append(q['size'][2])
    x=np.vstack(points);h=np.repeat(scale,len(xy))
    ids=np.repeat(np.arange(len(rows)),len(xy));cols=np.tile(np.arange(len(xy)),len(rows))
    k0=get(wk/'depth_poses.json');dense=loc('dense')
    inventory={r['filename']:r for r in csv.DictReader((dense/'inventory.csv').read_text().splitlines())}
    history=[[]for t in rows]
    for j,(gi,c) in enumerate(cams.items()):
        rel=x-c['C'];v=rel@np.array(c['R']).T
        fx,fy,cx,cy=k0[gi]
        z=v[:,2];valid=(z>0)&(-rel[:,2]>.71*np.linalg.norm(rel,axis=1))
        u,l=np.floor(v[:,:2]/np.maximum(z,.01)[:,None]*[fx,fy]+[cx,cy]).astype('i').T
        rec=inventory[Path(c['file']).name]
        inside=valid&(u>1)&(l>1)&(u<int(rec['width'])-1)&(l<int(rec['height'])-1)
        if not inside.any():continue
        rawz=depth(rec['filename'],rec)
        ii=np.flatnonzero(inside);dist=rawz[l[ii],u[ii]]
        measure=(dist-z[ii])*rel[ii,2]/z[ii]
        obs=np.full((len(rows),len(xy)),np.nan,'f')
        obs[ids[ii],cols[ii]]=np.where((dist>0)&np.isfinite(dist),measure,np.nan)
        free=(abs(obs)<.28).sum(1);up=((obs>.64)&(obs<=np.array(scale)[:,None]+.72)).sum(1)
        for i in np.flatnonzero((free>=7)|(up>=7)):
            history[i].append([int(gi),int(free[i]),int(up[i]),float(np.nanmedian(obs[i]))])
        if j%200==0:print('views',j,round(time.time()-tm,1))
    summary=[];cnt=Counter()
    for j,y in enumerate(history):
        clear=[i for i,n,v,_ in y if n>=11 and v<=1]
        hit=[i for i,n,v,_ in y if v>=10 and n<=1]
        q=rows[j]
        primary=[i for i in clear if min(abs(timestamp(k)-timestamp(i))for k in q['views'])>=40]
        count=epoch_count(primary)
        reason='insufficient' if len(hit)<2 else 'support'
        if len(clear)>=2 and len(clear)>len(hit) and len(hit)<2:reason='clear'
        elif len(primary)>=2 and len(hit)>=2:reason='variable'
        elif len(primary)>=2:reason='conflict'
        summary.append(dict(index=j,views=hit,empty=clear,distinct=primary,empty_epochs=count,full_epochs=epoch_count(hit),verdict=reason))
        cnt[reason]+=1
    dump(root/(source+'-time.json'),dict(candidates_sha=sha(fp),summary=summary,aggregate=cnt,all_data=history))
    print('candidates',len(rows),cnt,'elapsed',round(time.time()-tm,1))
if __name__=='__main__':inspect()
