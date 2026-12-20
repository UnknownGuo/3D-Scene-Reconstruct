"""Targeted second looks for weak, changing or lost associations, with no new detector settings."""
from clockwork import *
from collections import defaultdict,Counter
from datetime import datetime,timezone
def stamp(i):return datetime.strptime(Path(cams[str(i)]['file']).name.split('_')[1],'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc).timestamp()
def plan():
    d=V/'area/revisit';d.mkdir(exist_ok=True)
    rows=get(wk/'vehicles.json');retired=get(wk/'vehicle-ids.json')['retired']
    check=[a for a in rows if a['time_uncertain'] or a['touch_uncertain'] or a['occupancy']['raised']<2]+[r for r in get(before/'vehicles.json') if r['id']in retired]
    xyz=np.array([[*a['xy'],a['z']+max(.65,.6*a['size'][2])]for a in check]);q0=[[]for _ in check]
    for key,c in cams.items():
        gi=int(key);u,z=proj(xyz,c);tm=stamp(gi)
        dist=np.linalg.norm(xyz-c['C'],axis=1);co=(c['C'][2]-xyz[:,2])/dist
        edge=np.minimum(u,[c['w'],c['h']]-u).min(1)
        m=(co>=.48)&(edge>300)&(z>=10)&(dist<280)
        for i in np.flatnonzero(m):
            current=check[i];known=current.get('support_ids',current['views'])
            if gi in known:continue
            late=min(abs(stamp(k)-tm) for k in known)
            score=2*co[i]-dist[i]/165+min(.45,edge[i]/2300)+.79*int(late>=40)
            size=int(np.clip(12.5*c['K'][0][0]/z[i],420,1220))
            rect=np.rint(np.r_[np.maximum(0,u[i]-size),np.minimum([c['w'],c['h']],u[i]+size)]).astype(int)
            q0[i].append((score,gi,tm,rect.tolist(),co[i],late))
    tasks=[];targets={}
    for q,can in zip(check,q0):
        got=[]
        for n in range(min(len(can),3)):
            ix=max(range(len(can)),key=lambda k:can[k][0]+.68*int(not got or min(abs(can[k][2]-a[2])for a in got)>40))
            row=can.pop(ix);got.append(row);val,gi,_,r,co,gap=row
            # When several vehicles share a single source crop reuse it only with full target margins.
            name=hashlib.sha256(json.dumps([gi,r,'native',meta['config_sha256'],receipt(gi)['source_sha256'],'crops-v1']).encode()).hexdigest()[:26]
            tasks.append(dict(name=name,gi=gi,mode='native',rect=r,rank=n,cell=q['id'],delay=gap,cos=co))
        targets[q['id']]=dict(xy=q['xy'],z=q['z'],size=q['size'],yaw=q['yaw'],retired=q['id'] in retired,views=q.get('support_ids',q['views']),count=len(got))
    dump(d/'targets.json',targets);dump(d/'tasks.json',tasks)
    print(len(targets),'vehicles',len(tasks),'crops',len({t['gi']for t in tasks}),'images',Counter(sum(z['cell']==k and z['delay']>=40 for z in tasks) for k in targets))
def execute():
    import local_gpu
    local_gpu.tasks=lambda stage:get(V/stage/'tasks.json')
    local_gpu.main('area/revisit')
if __name__=='__main__':
    import sys
    if 'gpu' in sys.argv:execute()
    else:plan()
