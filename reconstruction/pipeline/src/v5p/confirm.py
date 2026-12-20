"""Generate a second set of genuine near-views without requiring a new detection first."""
from basis import *
from cars import bilinear
import cv2
def build(s):
    d,mp,c,dp,fs=sources(s);o,shape=properties(rect(s));out=target(s)
    g,p,a=inputs(s);models=load(out/'vehicles.pose.json')
    centres=[dict(key=v['id'],center=v['center'],z=v['bottom']+min(1.5,v['top']-v['bottom']),frames=v['frames'],status=v['status']) for v in models]
    # Audit unused boxes as a separate proposal pool. They never count as confirmations.
    pool=[]
    for j,(n,f) in enumerate(fs.items()):
        q=json.loads(str(np.load(baseline(s)/'seg'/(Path(n).stem+'.npz'))['candidates']))
        for b in q:
            if b['cid']!=7:continue
            x,y,X,Y=b['box']
            if min(x,y,f[-2]-X,f[-1]-Y)<2 or min(X-x,Y-y)<10:continue
            uv=np.array([[(x+X)/2,(y+Y)/2],[x,y],[X,Y]])
            z=float(np.median(a['dtm']))+1.0
            for _ in range(3):
                xy=camxy(uv,f,z)-o
                z=float(bilinear(a['dtm'],xy[:1])[0])+1.0
            u,v=xy[0]
            if not (0<=u<shape[1]/2 and 0<=v<shape[0]/2):continue
            if a['w'][int(v*2),int(u*2)] or a['src'][int(v*2),int(u*2)]==0:continue
            if not (2.25<np.linalg.norm(xy[1]-xy[2])<12):continue
            if any(np.linalg.norm(np.array(p['center'])-xy[0])<1.58 for p in centres):continue
            pool.append((float(b['score']),n,xy[0],z))
    grouped=[]
    for sc,n,xy,z in sorted(pool,key=lambda a:-a[0]):
        if any(np.linalg.norm(xy-x[0])<1.6 for x in grouped):continue
        group=[v for v in pool if np.linalg.norm(v[2]-xy)<1.1]
        cameras=list(dict.fromkeys(v[1] for v in group))
        c=np.median([v[2] for v in group],axis=0)
        if len(cameras)<2 and sc<.35:continue
        grouped.append((c,cameras))
        centres.append(dict(key='E%03d'%len(grouped),center=c,z=z+.24,frames=cameras,status='extra',peak=sc))
    save(out/'proposal_index.json',centres)
    refs=defaultdict(list)
    if not centres:save(out/'views.json',[]);return
    xyz=np.array([np.r_[o+c['center'],c['z']] for c in centres])
    for j,(n,f) in enumerate(fs.items()):
        uv,z,ok=project(xyz,f)
        if not ok.any():continue
        D=depth(dp/(n+'.geometric.bin'))
        for l in np.flatnonzero(ok):
            k=centres[l];x,y=uv[l];t=z[l]
            ray=f[2]-xyz[l];slope=ray[2]/np.linalg.norm(ray)
            pxm=f[3][0,0]/max(t,1.)
            if min(x,y,f[-2]-x,f[-1]-y)<pxm*1.65 or slope<.50:continue
            dist=D[int(y),int(x)]
            if dist>0 and dist<t-2.1:continue
            source=n in k['frames']
            score=.75*slope+.25*source+.13*(dist>0 and abs(dist-t)<1.2)
            refs[k['key']].append(dict(score=score,source=source,n=n,j=j,x=x,y=y,scale=pxm,ray=ray))
    # Balance boxes that seeded the candidate with other registered views.
    images=defaultdict(list)
    for key,v in refs.items():
        for order in range(min(6,len(v))):
            ix=max(range(len(v)),key=lambda j:v[j]['score']+.25*(v[j]['source']==(order%2==0)))
            it=v.pop(ix);it['key']=key;it['rank']=order;images[it['n']].append(it)
            for q in v:
                theta=np.arccos(np.clip(q['ray']@it['ray']/np.linalg.norm(q['ray'])/np.linalg.norm(it['ray']),-1,1))
                q['score']-=.35*max(0,1-theta/.35)
    folder=out/'cars';folder.mkdir(exist_ok=True)
    meta=[]
    for n,items in images.items():
        photo=Image.open(d/'images'/n)
        for row in items:
            x,y,r=round(row['x']),round(row['y']),round(row['scale']*4.5)
            c=photo.crop((x-r,y-r,x+r,y+r)).resize((336,336),Image.Resampling.LANCZOS)
            path=folder/(row['key']+'_'+str(row['rank'])+'.png')
            c.save(path)
            meta.append(dict(id=row['key'],file=path.name,frame=n,source=row['source'],rank=row['rank'],size=r*2))
    save(out/'views.json',meta);print('objects',s,len(models),'additional',len(grouped),'crops',len(meta),flush=True)
if __name__=='__main__':
    for s in get_sites():build(s)
