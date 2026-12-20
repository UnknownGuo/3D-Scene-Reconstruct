"""Project independent observations, then check the position against occupancy and time.
No evaluation references or case-specific geometry are used in fitting.
"""
from clockwork import *
import sys,datetime,collections,math
from common import Grid,Scene,base
from masks import rays
from cars import Catalog,consensus,fit,outline,rot
from shapely.geometry import shape
import shapely as sh
def unpack(k):
    return np.unpackbits(np.frombuffer(bytes.fromhex(k['data']),'u1'))[:k['w']*k['h']].reshape(k['h'],k['w'])
def extract(t,g,d):
    c=cams[str(t['gi'])];src=[c['w'],c['h']]
    a,b,u,v=t.get('crop',[0,0,*src]);wh=t.get('frame',get(path(t['gi']))['model_wh'])
    sc=np.array([u-a,v-b])/wh;C=np.array(c['C'])
    for j,det in enumerate(t['det']):
        if det['label']!='vehicle' or not det.get('mask'):continue
        k=det['mask']
        if min(k['x'],k['y'],wh[0]-k['x']-k['w'],wh[1]-k['y']-k['h'])<1:continue
        mask=unpack(k)
        loops=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if not loops:continue
        loop=max(loops,key=cv2.contourArea)
        if cv2.contourArea(loop)<15 or cv2.contourArea(loop)<k['pixels']*.46:continue
        uv=(loop[:,0]+[k['x']+.5,k['y']+.5])*sc+[a,b]
        dirs=rays(uv,c)
        if dirs[:,2].max()>-.23:continue
        z=prior
        for _ in range(3):
            xy=C[:2]+dirs[:,:2]*((z-C[2])/dirs[:,2:])
            z=float(g.bilinear(d['terrain'],xy.mean(0))[0])+.82
        (x,y),(L,W),ang=cv2.minAreaRect(np.float32(xy))
        if L<W:L,W,ang=W,L,ang+90
        if not g.value(d['e'],[x,y],False) or not (2.2<L<15.5 and .92<W<5.1 and L>1.18*W):continue
        fac=cv2.contourArea(np.float32(xy))/(L*W)
        if fac<.45:continue
        yield dict(frame=t['gi'],xy=[x,y],z=z-.82,axis=ang%180,length=L,width=W,boxfill=fac,conf=det['score'],tilt=float(-c['R'][2][2]),p=np.round(xy[::max(1,len(xy)//60)],4).tolist(),source=t.get('mode','restore'),instance=j,quality=k['q'],patch=t.get('crop'))
def timestamp(i):
    s=Path(cams[str(i)]['file']).name.split('_')[1]
    return datetime.datetime.strptime(s,'%Y%m%d%H%M%S').replace(tzinfo=datetime.timezone.utc).timestamp()
def occupancy(g,d,cl,x,yaw):
    rr,cc=g.rc(x);r,c=np.mgrid[rr-5:rr+6,cc-5:cc+6];p=g.xy(r,c)
    rel=(p-x)@rot(yaw).T
    keep=(np.abs(rel[...,0])<1.22)&(np.abs(rel[...,1])<.64)&g.valid(np.stack([r,c],-1))
    sl=r[keep],c[keep]
    surf=d['height'][sl];h=cl['maxz'][sl]-d['terrain'][sl]
    cnt=cl['cnt'][sl];obs=(cnt>=3)&d['valid'][sl]
    solid=obs&(h>.64)&(h<3.85)&(surf>.35)&(surf<4)
    road=obs&(abs(surf)<.29)&(h<.44)
    return dict(n=len(h),supported=int(obs.sum()),clear=int(road.sum()),raised=int(solid.sum()),height=float(np.median(h[solid])) if solid.any() else None)
def dedupe(rows):
    by=collections.defaultdict(list);out=[]
    def score(r):return r['boxfill']*.45+r.get('quality',.7)*.30+r['conf']*.1+dict(native=.12,restore=.08).get(r.get('source'),0)
    for r in sorted(rows,key=score,reverse=True):
        here=by[r['frame']]
        if any(math.dist(q['xy'],r['xy'])<1.05 for q in here):continue
        here.append(r);out.append(r)
    return sorted(out,key=lambda a:(a['frame'],a['xy'][0],a['xy'][1]))
def candidates(stage,mode,g,d):
    global prior
    prior=np.median(d['terrain'][d['valid']])+.82
    rows=get(before/'mask_observations.json')
    root=V/stage
    if stage=='pilot':
        tile={t['id'] for t in get(root/'tiles.json')}
        def allowed(x):
            return '%+03d_%+03d'%tuple(np.floor(np.array(x)/32).astype(int)) in tile
    else:
        def allowed(x):return True
    paths=[]
    if stage=='pilot' and mode not in ['base','coarse','native']:
        paths=sorted((root/'uncapped').glob('*.json'))
    if (root/'tasks.json').exists():
        acceptable={'restore'} if mode=='cap' else {'native','restore'} if mode=='both' else {mode}
        for u in get(root/'tasks.json'):
            f=V/'cache/crops'/(u['name']+'.json')
            if u['mode'] in acceptable and f.exists():paths.append(f)
    add=[];replace=set()
    for p in paths:
        data=get(p)
        if not data.get('replay',True):raise RuntimeError('non-reproducible control: '+str(p))
        if data['source']!=receipt(data['gi'])['source_sha256']:raise RuntimeError('moved frame')
        if data.get('mode','restore')=='restore':replace.add(data['gi'])
        add.extend(extract(data,g,d))
    if mode in ['coarse','native']:rows=[]
    items=[r for r in rows if r['frame'] not in replace and allowed(r['xy'])]+[r for r in add if allowed(r['xy'])]
    return dedupe(items)
def run(stage,mode):
    global cl
    s=Scene();g,d=base(s);cl={k:v for k,v in np.load(wk/'cloud.npz').items() if k in ['maxz','cnt']}
    obs=candidates(stage,mode,g,d);root=V/stage
    groups=consensus(obs);lib=Catalog(s)
    keep=[];bad=[];count=collections.Counter()
    for group in sorted(groups,key=lambda a:-a['n']):
        a=occupancy(g,d,cl,group['xy'],group['yaw'])
        reason=None
        views=sorted(set(obs[j]['frame'] for j in group['ids']))
        tm=np.array([timestamp(i) for i in views]);epochs=int(1+(np.diff(np.sort(tm))>40).sum())
        if a['clear']>=max(5,.65*a['n']) and a['raised']<2:
            reason='clear_road_time_conflict' if epochs>=2 else 'clear_road'
        if not reason:
            q,reason=fit(g,d,cl,obs,cams,group,lib)
        if reason:
            bad.append(dict(xy=group['xy'],why=reason,views=views,occupancy=a,epochs=epochs));count[reason]+=1
            continue
        q.update(occupancy=a,epochs=epochs,span_s=np.ptp(tm),observations=group['ids'])
        # Repeated independent views can constrain the width better than a full-size car prior.
        widths=np.array([obs[i]['width'] for i in group['ids']])
        q['observed_width']=float(np.median(widths))
        if len(widths)>=3 and np.percentile(widths,65)<1.45 and a['raised']>=3:
            nominal=np.array(lib.choices['van']['dims'])
            q['initial_kind']=q['kind']
            q['kind']='van'
            dims=np.array([np.clip(q['size'][0],2.6,4.4),np.median(widths),np.clip(a['height'],1.1,2.5)])
            q.update(scale=dims/nominal,size=dims,proxy_kind='narrow',uncertain=True,direction_uncertain=True)
        keep.append(q)
    run=dict(n=len(obs),groups=len(groups),sources=collections.Counter(r.get('source','original') for r in obs),candidates=keep,exclusions=count)
    dump(root/(mode+'-obs.json'),obs);dump(root/(mode+'-rejects.json'),bad);dump(root/(mode+'-candidates.json'),run)
    print(stage,mode,'sources',run['sources'],'groups',len(groups),'fit',len(keep),count,flush=True)
    return keep
def validate_layout(stage,mode,rows):
    bld=[shape(t['poly'])for t in get(before/'footprints.json')];index=sh.STRtree(bld)
    polys=[];objects=[];bad=collections.Counter()
    for q in sorted(rows,key=lambda row:-row['score']):
        bb=outline(q['xy'],q['yaw'],*q['size'][:2])
        if any(bb.intersection(bld[i]).area>.025 for i in index.query(bb)):bad['building']+=1;continue
        if any(bb.intersection(p).area>.025 for p in polys if bb.intersects(p)):bad['overlap']+=1;continue
        polys.append(bb);objects.append(q)
    print('after scene placement',len(objects),bad);dump(V/stage/(mode+'-objs.json'),objects)
if __name__=='__main__':
    stage,mode=sys.argv[1:3];rows=run(stage,mode);validate_layout(stage,mode,rows)
