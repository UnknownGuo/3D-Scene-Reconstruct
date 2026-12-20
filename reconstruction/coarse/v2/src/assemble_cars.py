"""Use real instance tracks, keep time conflicts separate, reuse stable IDs and check the final positions."""
from clockwork import *
from cars import outline
from common import Scene,base,decode,groupfile
from scipy.optimize import linear_sum_assignment
from collections import Counter
from place import solve
from chassis import adjust
import shutil
def identify(rows,old):
    before_xy=np.array([i['xy']for i in old]);cur=np.array([i['xy']for i in rows]);d=np.linalg.norm(before_xy[:,None]-cur,axis=2)
    box=lambda q:outline(q['xy'],q['yaw'],*q['size'][:2])
    bb=[box(r)for r in old];cc=[box(r)for r in rows];iou=np.zeros(d.shape)
    for i,j in zip(*np.nonzero(d<1.25)):
        area=bb[i].intersection(cc[j]).area
        iou[i,j]=area/(bb[i].area+cc[j].area-area)
    ok=iou>.36
    a,b=linear_sum_assignment(-10*ok.astype(int)-iou)
    ids={j:old[i]['id']for i,j in zip(a,b) if ok[i,j]}
    N=max(int(k['id'][1:]) for k in old);known=len(ids)
    for j in range(len(rows)):
        if j not in ids:N+=1;ids[j]='V%04d'%N
    assert len(set(ids.values()))==len(ids)
    return ids,known
def run(move=True):
    root=V/'area';s=Scene();src=root/'both-candidates.json';raw=get(src)
    t=get(root/'both-time.json');assert t['candidates_sha']==sha(src)
    obs=get(root/'both-obs.json')
    keep=[];exclude=[]
    for i,(q,trial) in enumerate(zip(raw['candidates'],t['summary'],strict=True)):
        assert i==trial['index']
        q['proposal']=i
        q['temporal']=trial['verdict']
        q['presence']=len(trial['views']);q['road_evidence']=len(trial['empty'])
        q['support_ids']=sorted(set(obs[j]['frame'] for j in q['observations']))
        assert q['count']==len(q['support_ids']) and all(str(c)in cams for c in q['support_ids'])
        if trial['verdict'] in ('clear','variable','conflict'):
            exclude.append(q);continue
        q['time_uncertain']=bool(q['epochs']<2 and trial['full_epochs']<2)
        keep.append(q)
    dump(wk/'time-review.json',exclude)
    dump(wk/'car_solutions.json',dict(candidates=keep,excluded=len(exclude),total=len(raw['candidates'])))
    solve(s)
    trial=V/'review/car-first';trial.mkdir(exist_ok=True)
    for name in ('vehicles.json','vehicles.npz','vehicle_flags.json','car_solutions.json'):shutil.copyfile(wk/name,trial/name)
    old=get(before/'vehicles.json');current=get(wk/'vehicles.json');idx,n=identify(current,old)
    for j,row in enumerate(current):row['id']=idx[j]
    dump(wk/'vehicles.json',current)
    print('reused',n,'added',len(current)-n,'retired',len(old)-n,'time excluded',len(exclude))
    dump(wk/'vehicle-ids.json',dict(matched=n,new=len(current)-n,retired=[k['id'] for k in old if k['id'] not in set(idx.values())]))
    adjust(s,move)
if __name__=='__main__':
    import sys
    run('--fixed' not in sys.argv)
