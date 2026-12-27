"""Native projected evidence and geometry-only plates of the sealed 4th option.
No review scenes. Color is a locator, material and small structure are inferred.
"""
from newviews4 import *
from draw4 import choose_view
def pixels(h,objs,j,C,rgb):
    pts=np.vstack([vertices(t)for t in objs[j]['parts']])
    uv,z=views.project(C,pts)
    if z.min()<.5 or not np.isfinite(uv).all():return None
    a,b=uv.min(0),uv.max(0)
    w,t=b-a;H,W=C['shape']
    if w<1.3 or t<1.3:return None
    xa,ya=np.maximum(0,np.floor(a-2).astype(int));xb,yb=np.minimum([W,H],np.ceil(b+2).astype(int))
    if xb<=xa or yb<=ya:return None
    K=C['K'].copy();K[:2,2]-=[xa,ya];c=dict(C,K=K,shape=[yb-ya,xb-xa])
    _,ids=render(c,make(h,objs))
    inside=float(np.maximum(0.,np.minimum([W,H],b)-np.maximum(a,0.)).prod()/(w*t))
    count=int((ids==j).sum())
    if inside<.49 or count<3:return None
    score=count**.33*inside*(min(1.,count/(w*t))+.10)**.25
    return score,unit(C['C']-pts.mean(0)),box(rgb,a,b),dict(rect=[a,b],projected=count,visibility=inside)
def looks(ev):
    if 'axis'in ev:
        u=np.array(ev['axis']);v=np.cross(u,Z)
        return (unit(.32*u+v+1.53*Z),unit(.39*u+v+.49*Z),unit(1.23*u+.50*v+.42*Z))
    M=np.asarray(ev['axes']);n=M[:,2];u=M[:,0]
    return (unit(n+.39*u+.34*Z),unit(n-.28*u+.16*Z),unit(-n-.73*u+.39*Z))
def detail(o):
    sc=isolated([o],[o['id']]);ev=o['evidence'];eye=looks(ev)[2]
    pos=0;focus=sc[0]
    for p in o['parts']:
        t=len(p['triangles'])if p['shape']=='mesh'else 12
        need(p['shape']in ('mesh','box'),'unexpected exterior shape')
        if p['name']in ('mounting_block','shaped_liner','drip_edge','coping'):sc[3][pos:pos+t]=bgr('e69a36')
        pos+=t
    need(pos==len(sc[1]),'part tint')
    if 'axis'in ev:
        u=np.asarray(ev['axis']);v=np.cross(u,Z)
        offset=u*(ev['length']*.5-.16)+np.asarray(ev['center'])
        focus=offset+np.array([x*u+y*v+z*Z for x in (-.15,.22)for y in [-ev['width']*.67,ev['width']*.67]for z in(-.24,.09)])
    return draw(sc,focus,eye,756,528,1.16,aa=1.62)[0]
def stills(sc,objs,slot,v):
    o=objs[slot];ev=o['evidence'];xyz=np.vstack([vertices(p)for p in o['parts']])
    look,close,_=looks(ev)
    sc=(sc[0],sc[1],sc[2],sc[3].copy());sc[3][sc[2]==slot]=bgr('10d7ca')
    def capture(frame,d,w,h,pad,aa):
        picture,info=draw(sc,frame,d,w,h,pad,aa=aa)
        tips=[t for t in info['tips']if t[0]==slot]
        return picture,tips
    d=choose_view(sc,v,look,[o['id']],objs)
    if 'axis'not in ev and d@np.asarray(ev['axes'])[:,2]<.33:d=look
    pic,tips=capture(v,d,960,672,1.11,1.5)
    if not tips:pic,tips=capture(v,look,960,672,1.11,1.75)
    need(tips and tips[0][3]>=2,'missing context marker')
    pin=tips[0][1:]
    direct=scene_for(sc,objs,slot)
    local,_=draw(direct,xyz,close,756,528,1.42,aa=1.50)
    return pic,pin,local,detail(o)
def scene_for(sc,objs,slot):
    # A separate copy keeps all triangles in place and excludes the overview tint.
    view=isolated([objs[slot]],[objs[slot]['id']])
    t=sc[3].copy();t[sc[2]==slot]=view[3]
    return sc[0],sc[1],sc[2],t
def build(k,add,m,h,objs,dest,cam):
    q=DATA/k;registry=load(q/'source.json');book=load(q/'primary.json');approved=load(q/'side_sources.json')
    need(all(m['inputs'][n]==digest(q/n) for n in ['source.json','primary.json','side_sources.json'])and registry['role']=='modeling','photo provenance')
    primary={r['i']:r for r in book['rows']}
    need([o['id']for o in objs[-len(add):]]==[o['id']for o in add],'order')
    sc=scene(h,objs);v=sc[0][np.unique(sc[1])]
    row=dict(key=k,base=len(objs)-len(add),extra=[])
    def emit(tag,image):
        p=dest/(tag+'.webp');webp(p,image)
        return dict(file=tag,sha=digest(p))
    for j in range(len(objs)-len(add),len(objs)):
        o=objs[j];ev=o['evidence'];uid='e_'+k.replace('/','_')+'_'+o['id']
        print(now(),k,o['id'],flush=True)
        ctx,pin,model,back=stills(sc,objs,j,v)
        main=emit(uid+'_ctx',ctx);front=emit(uid+'_front',model);seat=emit(uid+'_seat',back)
        pool=[]
        for i in ev['frame_ids']:
            if 'axis'in ev:
                v0=primary[i];p=q/'primary'/v0['file'];name=v0['name']
                need(views.get_role(name)=='primary' and registry['receipts'][name]==v0['source']and digest(p)==v0['sha'],'unauthorized primary image')
                with np.load(p)as f:C=dict(f)
                rgb=C['rgb']
            else:
                photo=cam.j['frames'][i];name=photo['name']
                need(photo['role']=='modeling'and views.get_role(name)=='primary' and name in approved and cam.index[name]==i,'unauthorized side image')
                rgb=cam.image(name);cam.depth(name)
                need(cam.receipts[name]==approved[name],'changed facade photo');C=cam.cams[name]
            entry=pixels(h,objs,j,C,rgb)
            if entry:entry[-1]['i']=i;pool.append(entry)
        chosen=[];photos=[]
        while pool and len(chosen)<3:
            def rank(entry):
                base=entry[0];dist=min([np.linalg.norm(entry[1]-u)for u in chosen]or[1.])
                return base*(.35+min(.93,dist))
            b=max(range(len(pool)),key=lambda i:rank(pool[i]))
            _,u,img,record=pool.pop(b);chosen.append(u)
            photos.append(dict(emit(uid+'_p'+str(len(chosen)),img),**record))
        need(len(photos)>=2,('less than two views',uid))
        spec={n:ev[n]for n in ('length','width','height','local_height','depth_fraction','mvs_step','max_return','correction','rows_prior','columns_prior','depth_frames','previous_decline','minimum_score','fit_baseline')if n in ev}
        row['extra'].append(dict(id=o['id'],kind=o['kind'],mode=o['choice']['selected'],parts=len(o['parts']),frames=ev['frame_ids'],spec=spec,
            context=main,pin=pin,front=front,seat=seat,photos=photos))
    return row
def run():
    folder,lock=read_release('envelope');stamp=load(folder/'verified.json');ledger=load(folder/'envelope.json')
    need(digest(folder/'locked.json')==stamp['lock']and digest(folder/'envelope.json')==lock['envelope_data']and stamp['primary_only'],'envelope integrity')
    dest=D/'docs/views_envelope';dest.mkdir(parents=True,exist_ok=True)
    rows={};counts=Counter();source=digest(Path(__file__))
    for site in sorted({k.split('/')[0]for k in ledger['accepted']}):
        cam=None
        for k,add in ledger['accepted'].items():
            if not k.startswith(site+'/'):continue
            p=dest/(k.replace('/','_')+'.json')
            if p.exists()and load(p)['assembly']==lock['keys'][k]['assembly']and load(p)['code']==source:
                row=load(p)
            else:
                if cam is None and any(t['id'].startswith('J')for t in add):cam=host(site)
                m,h,objs=read_assembly(folder,lock,k)
                row=build(k,add,m,h,objs,dest,cam)
                row.update(assembly=lock['keys'][k]['assembly'],code=source)
                write(p,row)
            need([x['id']for x in row['extra']]==[x['id']for x in add],'component dropped')
            rows[k]=row;counts.update(len(x['photos'])for x in row['extra'])
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    write(dest/'rows.json',dict(rows=rows,counts=counts,lock=stamp['lock'],source=source))
    print('PLATES',len(rows),counts)
if __name__=='__main__':run()
