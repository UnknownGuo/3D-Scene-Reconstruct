"""A common-camera rendering of the full distinct final models, for offline inspection only.
Unchanged local meshes and groups reuse their original same-view images. Never infer from review depth.
"""
from orbit4 import *
from assess4 import COLORS
from paired4 import effect
cv2.setNumThreads(1)
EXTRA=('roof_upstand','framed_window','service_panel','raised_hood','low_hood','ridge_cover','rooflight')
def render_four(k,prior,reference,release,dst,cam):
    f,fg,initial=read_assembly(*prior,k);m,h,groups=read_assembly(*release,k)
    n=len(initial);identity=release[1]['keys'][k]['assembly']
    need(m['geometry']==f['geometry']and all(u['id']==z['id']and z['kind']==u['kind']and z['parts'][:len(u['parts'])]==u['parts']
         for z,u in zip(groups,initial))and len(groups)>=n and all(q['kind']in EXTRA for q in groups[n:]),'not a derivative')
    ev=load(asset(k)/'views.json');need(ev['decision']==prior[1]['keys'][k]['assembly'],'incorrect primary view')
    loc='v_'+k.replace('/','_')+'_';media={}
    def take(name,image,limit=1640):
        tag=loc+name;p=dst/(tag+'.webp');webp(p,image,limit)
        media[name]=dict(file=tag,sha=digest(p))
    h0=base(k);old=old_assembly(k)
    original=scene(h0,[]);v3=scene(h0,old)if old else original
    last=scene(h,groups);raw=scene(fg,initial)
    frame=np.vstack([obj[0][np.unique(obj[1])]for obj in (original,raw,v3)])
    d=np.asarray(ev['metrics']['v4']['direction'])
    im,e=draw(last,frame,d,pad=1.105,aa=1.60)
    need(abs(e['ppm']-ev['metrics']['v4']['ppm'])<1e-5,'unequal camera')
    R,center,scale,mid=camera(frame,d,1032,688,1.105)
    p=last[0][np.unique(last[1])]@R-center
    outside=np.any(np.abs(p[:,:2]*scale)>[516,344],axis=1)
    need(not outside.any(),'cropped new geometry '+k)
    take('full',im);take('thumb',im,405)
    q=DATA/k
    image=cv2.imread(str(q/'survey.png'));H,W=image.shape[:2]
    with np.load(q/'surface.npz')as a:plan=a['R'],a['lo'],float(a['step']),W,H
    scale=min(2.,1440/max(H,W))
    overhead,tips=draw(last,frame,Z,round(scale*W),round(scale*H),aa=1.45,plan=plan)
    take('plan',overhead)
    record=reference['picked'];src=load(q/'source.json')
    need(digest(q/'source.json')==m['inputs']['source.json']and src['role']=='modeling','provenance')
    r=next(x for x in src['framebook']if x['i']==record['i']and x['role']==record['role'])
    name=r['name']
    need(cam.index[name]==r['i'] and views.get_role(name)==r['role']and r['role']in('primary','review') and
         cam.j['frames'][r['i']]['role']=='modeling' and record['crop']==r['crop']and record['image_hash']==cam.hash[name],'unauthorized photograph')
    a,b,c,t=r['crop'];rgb=cam.image(name)[b:t,a:c]
    need(cam.receipts[name]['image']==record['image_hash'],'wrong pixels')
    C=dict(cam.cams[name]);K=C['K'].copy();K[:2,2]-=[a,b];C.update(K=K,shape=rgb.shape[:2])
    z0,_=render(C,original[:3]);zp,ip=render(C,raw[:3])
    need(int((ip>=0).sum())==record['pixels']and rgb.shape[:2]==z0.shape,'primary projection drift')
    # Confirm the exact decoded photo instead of comparing JPEG re-encoding.
    test=rgb
    if max(rgb.shape[:2])>1640:
        factor=1640/max(rgb.shape[:2]);test=cv2.resize(rgb,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
    ok,temp=cv2.imencode('.webp',test,[cv2.IMWRITE_WEBP_QUALITY,92])
    need(ok and np.array_equal(cv2.imdecode(temp,cv2.IMREAD_COLOR),cv2.imread(str(asset(k)/'photo.webp'))),'different photo')
    z,ix=render(C,last[:3]);COLORS.update({key:'10d7ca' for key in EXTRA})
    take('overlay',paint(rgb,z,ix,groups,z0))
    dest=dst/(loc+'spin.webp')
    # Use the exact original turntable heading for continuity.
    seed=frames(fg,initial)[1]
    rotation=sheet(last,seed,dest);media['spin']=dict(file=loc+'spin',sha=rotation['sha'])
    info=dict(key=k,assembly=identity,media=media,turns=rotation['frames'],picked=record['i'],pixels=int((ix>=0).sum()),
         present=len(np.unique(ix[ix>=0])),visible_new=len(np.unique(ix[ix>=n])),points=dict(full=e['tips'],plan=tips['tips']),
         extra=[dict(id=o['id'],kind=o['kind'])for o in groups[n:]],ppm=e['ppm'])
    return info
def run():
    prior=read_release('physical');release=read_release('envelope')
    seal=load(release[0]/'verified.json');token=digest(release[0]/'locked.json')
    metrics=D/'review/envelope';scores=load(metrics/'summary.json')
    need(token==seal['lock']==scores['spec']['releases']['envelope']and scores['roster']==digest(metrics/'roster.json')and not seal['formal'],'verify first')
    baseline=digest(prior[0]/'locked.json');need(baseline==scores['spec']['releases']['physical'],'wrong primary')
    allkeys=readlist();result={};cnt=Counter();dst=D/'docs/combined'
    dst.mkdir(exist_ok=True,parents=True);code=digest(Path(__file__))
    for s in sorted({k.split('/')[0]for k in allkeys}):
        cam=None
        for k in allkeys:
            if not k.startswith(s+'/'):continue
            new=release[1]['keys'][k];old=prior[1]['keys'][k];path=metrics/k/'paired.json';paired=load(path);e=paired['metrics']['expanded']
            need(paired['roster']==scores['roster']and paired['key']==k,'score registration')
            r=dict(groups=new['active'],parts=new['parts'],pixels=e['pixels'],mae=e.get('mae2',[]),effect=effect(e,1,5),receipt=digest(path))
            if new!=old:
                state=dst/(k.replace('/','_')+'.json')
                if state.exists()and load(state)['assembly']==new['assembly']and load(state)['code']==code:
                    item=load(state)
                else:
                    if cam is None:cam=host(s)
                    rec=load(locations('physical',k)/'assessment.json')
                    need(rec['release']==baseline and rec['key']==k,'old photo')
                    item=render_four(k,prior,rec,release,dst,cam)
                    item['code']=code;write(state,item)
                need(len(item['extra'])==new['active']-old['active'],'appended items')
                r.update(view=item);cnt.update(changed=1,media=len(item['media']),angles=item['turns'],new=len(item['extra']))
                print(now(),cnt['changed'],k,len(item['extra']),item['visible_new'],flush=True)
            result[k]=r;cnt.update(groups=r['groups'],parts=r['parts'],coverage=int(bool(r['groups'])),pixels=e['pixels'])
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    ref=scores['scopes']['all']
    need(len(result)==ref['n']and cnt['pixels']==ref['metrics']['expanded']['pixels'] and all(cnt[x]==ref[x]for x in ('groups','parts','coverage')),'projection totals')
    write(dst/'index.json',dict(rows=result,counts=cnt,lock=token,primary=baseline,scores=digest(metrics/'summary.json'),code=code))
    print('INTEGRATED OVERVIEWS',cnt,flush=True)
if __name__=='__main__':run()
