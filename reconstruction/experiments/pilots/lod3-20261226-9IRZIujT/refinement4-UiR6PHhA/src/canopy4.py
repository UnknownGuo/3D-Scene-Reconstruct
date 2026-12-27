"""Select broad openings only if they preserve physical support, improve front exposure
and beat the local solution AND LoD2.2 on the unchanged depth loss. Beam endpoints
are inferred only between measured opposite top boundaries, with primary image checks."""
from porch4 import *
from physical4 import to_object
def compatible(o,v):
    # Cross-members are above the collector. Compare actual vertical separation.
    if 'roof_beam'not in (o['kind'],v['kind']):return False
    lo,hi=[(np.min(t[:,2]),np.max(t[:,2]))for t in (np.vstack([vertices(p)for p in j['parts']])for j in (o,v))]
    return lo[0]>hi[1]+.045 or hi[0]>lo[1]+.045
def support_ok(o,d):
    e=o['evidence'];p,q=np.asarray(e['seats'])
    ring=sh.from_geojson(d['cut']);bar=body(o)
    need(max(ring.boundary.distance(Point(X))for X in (p,q))<.003,'beam seat moved')
    need(bar.intersection(ring).area>.962*bar.area and bar.distance(ring.boundary)<.004,'beam outside opening')
    part=o['parts'][0]
    need(abs(d['top']-part['pos'][2]-part['size'][2]*.5)<.003,'uneven top')
def profiles(C,world):
    w=world.shape[:2];uv,z=views.project(C,world.reshape(-1,3));u,v=uv.reshape(*w,2).transpose(2,0,1).astype('f')
    im=C['rgb']
    p=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return cv2.cvtColor(p,cv2.COLOR_BGR2GRAY).astype('f')
def beam(data,proposal,desc,h,d,cams,i):
    need(desc['feature']=='raised_beam'and len(desc['line'])==4 and desc['confidence']>=48,'not a cross-beam')
    z=d['top'];span=sh.from_geojson(d['cut'])
    raw=data['orig'];mat=data['mat'];lo=data['lo'];H,W=raw.shape[:2];s=data['step']
    xy=np.asarray(desc['line']).reshape(-1,2)*[W,H]*s/1000.
    a,b=xy;dist=length(a-b);need(.95<dist<9.3,'unexpected span')
    axis=int(np.argmax(abs(a-b)));need(abs(a[1-axis]-b[1-axis])<.30,'not a straight span')
    A=mat[:,axis];B=mat[:,1-axis];A0=(np.mean(xy,0)+lo)@mat.T
    step=.024
    x=np.arange(-.97,.98,step);y=np.linspace(-.41,.41,54)*dist
    uv=A0+x[None,:,None]*B+y[:,None,None]*A
    w=np.clip(desc['width_cm']*.01,.115,.34);l=max(2,round(w*.624/step))
    world=np.dstack([uv,np.full(uv.shape[:2],z)])
    data0=[]
    for f,C in cams:
        if f['dir'][2]<.42:continue
        img=profiles(C,world)
        valid=img>1
        segment=img[:,l:-l];left=img[:,:-2*l];right=img[:,2*l:]
        hit=valid[:,l:-l]&valid[:,:-2*l]&valid[:,2*l:]
        contrast=np.where(hit,np.where((segment-left)*(segment-right)>0,np.minimum(abs(segment-left),abs(segment-right)),0),0)
        weighted=contrast.clip(0,48).mean(0)*(hit.mean(0)>.60)
        data0.append((f['i'],weighted,(contrast>9).mean(0)))
    need(len(data0)>=2,'unmeasured line')
    val=np.stack([v for _,v,t in data0])
    x=x[l:-l]
    score=np.sort(val,0)[-2:].mean(0)+.22*val.mean(0)-abs(x)*4.5
    score[abs(x)>.595]=-1
    j=int(np.argmax(score))
    frames=[t[0] for t in data0 if t[1][j]>6.4 and t[2][j]>.31]
    need(len(frames)>=2 and score[j]>7.1,'line not matched twice')
    center=A0+B*x[j]
    crosses=sh.get_parts(span.intersection(LineString([center-A*12,center+A*12])))
    lst=[t for t in crosses if t.geom_type=='LineString' and t.distance(Point(center))<.17 and .71*dist<t.length<1.62*dist and t.length<9.4]
    need(lst,'no second beam seat')
    endpts=np.asarray(lst[0].coords)[[0,-1]]
    mid=endpts.mean(0);p,q=endpts
    upper,_,high=plane_parts(h,z)
    need(all(upper.contains(Point(pt))for pt in endpts),'unsupported endpoint')
    H0=float(np.clip(w*1.57,.21,.42))
    k=dict(phase='upper_grid',frame_ids=frames,feature=desc,grid=proposal['grids'],width_source='prior',height_source='prior',contrast_score=score[j],matched_shift_m=x[j],seats=endpts,level=z)
    a0=Mounted('roof_beam',k)
    a0.box('lintel','concrete',np.r_[mid,z-H0*.5],np.r_[A,0.],np.r_[B,0.],length(q-p),w,H0)
    o=to_object(a0,'upper_beam_on_two_edges','span'+str(i),116)
    support_ok(o,d)
    return o
def pick(variants,score):
    init,local=variants[:2]
    need(score['pixels']>=220 and score['views']>=2,'court lacks primary evidence')
    valid=[i for i,v in enumerate(variants) if i>=2 and v['level_loss']<min(local['level_loss'],init['level_loss']) and v['sky']['mid']>=local['sky']['mid']-1.e-9 and v['n']>=local['n']]
    if not valid:return 1
    return min(valid,key=lambda i:(-variants[i]['n'],variants[i]['level_loss'],-variants[i]['sky']['mid']))
def finish(k):
    src=DATA/k;path=src/'physical_deck.json';dest=D/'roofstudy'/k;out=dest/'alternates.json'
    info=load(out);opts=info['variants'];j=pick(opts,info['score'])
    chosen=opts[j];d=chosen['deck'];h=base(k)
    data,request=priors(k)
    reference=stage(src);group=chosen['units']
    beams=[];failures=[];extra=None
    spans=request['outline']['spans'];cams=list(primary(src,False))if spans else []
    for i,desc in enumerate(spans):
        try:
            ob=beam(data,request,desc,h,d,cams,i)
            need(not any(conflict(body(ob),body(other))and not compatible(ob,other)for other in group+beams),'intersects host equipment')
            beams.append(ob)
        except ValueError as ex:failures.append(dict(id=i,reason=str(ex)))
    capture=sun_fraction(group,d,beams)
    if beams:
        before=[render(C,make(h,[]))[0]for f,C in cams]
        old=opts[1]
        scenes=[make(change(h,old['deck']),old['units']),make(change(h,d),group),make(change(h,d),group+beams)]
        best,extra=assess(cams,before,scenes)
        if extra['cost'][3]>=min(extra['cost'][0],extra['cost'][1]) or capture['mid']<old['sky']['mid']-.0001:
            failures.append(dict(id='all',reason='roof beam validation regression'));beams=[];capture=chosen['sky']
    winners={o['candidate'] for o in group}
    prior=[o for o in reference['denied']if o['candidate']not in winners]
    output=dict(key=k,decision=j,deck=d,models=group+beams,denied=prior,
        previous=reference['comparison'],replaced_ledger=[o for o in reference['denied']if o['candidate']in winners],
        previous_units=opts[1]['n'],previous_sky=opts[1]['sky'],after_sky=capture,
        survey=digest(dest/'outline.json'),variants=digest(out),beam_decision=extra,beam_failures=failures,
        assignment='Retain primary depth improvement over original and local solutions, require equal or better 45/60 degree exposure. Among viable alternatives prefer complete confirmed groups, then lowest depth loss.',
        scores=[{p:o[p]for p in ('label','level_loss','near','n','sky')}for o in opts])
    write(path,output)
    print(k,'choice',j,len(group),'sky',round(100*opts[1]['sky']['mid']),round(100*capture['mid']),'beams',len(beams),Counter(i['reason']for i in failures))
if __name__=='__main__':
    for key in (sys.argv[1:]or terraces()):finish(key)
