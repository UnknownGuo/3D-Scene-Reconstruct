"""Predeclared image grid on isolated camera times. No geometry can be consulted for the grid labels."""
from inspect_holdout import *
from witness import confirm
from collections import Counter
LIMITS=dict(vineyard=4,industrial=8,plymouth=12)
LETTERS='BTVWG';CLASSES={'building':'B','vehicle':'V','tree':'T'}
def frames(photos,limit):
    good=sorted([r for r in photos if r['status']=='located'],key=lambda r:r['name'])
    n=min(limit,len(good))
    return [good[int((i+.5)*len(good)/n)] for i in range(n)]
def grid(width,height):
    x=((np.arange(6)+.5)*width/6.).astype(int)
    y=((np.arange(4)+.5)*height/4.).astype(int)
    return np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
def dots(im,pts,valid):
    m=im.copy()
    for (x,y),v in zip(pts,valid):
        if not v:continue
        cv2.circle(m,(x,y),11,(0,0,0),4,cv2.LINE_AA)
        cv2.circle(m,(x,y),11,(255,255,255),2,cv2.LINE_AA)
        cv2.circle(m,(x,y),2,(235,39,57),-1,cv2.LINE_AA)
    return m
def parameters(name):
    require(re.fullmatch('[a-zA-Z0-9_-]+',name),'run tag')
    ref=X/'witnessed'/(name+'.json')
    checks=confirm(ref)
    require(set(checks['sites'])==set(LIMITS),'all releases required')
    return ref,checks['sites'],X/'witnessed'/(name+'-grid')
def isolated(site,run):
    root=path_for(site,run['batch'])
    poses=load(root/'evaluation/result.json')
    src=load(root/'source.json')
    require(poses['release']==run['frozen'] and run['source']==src['digest']==poses['source'],'wrong query release')
    allowed={t['name']:t for t in src['files']if t['role']=='check'}
    require(len(allowed)==poses['tested']==len(poses['poses']) and set(allowed)=={t['name']for t in poses['poses']},'missing queries')
    batch=frames(poses['poses'],LIMITS[site])
    yield root,poses,batch
    for pose in batch:
        real,valid,world=undistort(allowed[pose['name']],pose,Path(src['root']))
        h,w=valid.shape;g=grid(w,h);x,y=g.T
        yield pose['name'],real,valid,world,g,valid[y,x]
def prepare(name):
    ref,sites,out=parameters(name)
    require(not (out/'labels.json').exists(),'labels sealed')
    form={};ledger={}
    for site,run in sites.items():
        it=isolated(site,run);p,r,b=next(it)
        data=[]
        for n,real,valid,world,pts,v in it:
            loc=out/site/(n+'-grid.jpg')
            loc.parent.mkdir(exist_ok=True,parents=True)
            writepic(loc,dots(real,pts,v),93)
            data.append(dict(name=n,file=loc.name,digest=sha(loc),valid=v.tolist()))
        ledger[site]=dict(tested=r['tested'],located=r['located'],query=sha(p/'evaluation/result.json'),frames=data)
        form[site]={t['name']:['______']*4 for t in data}
        log(site,len(b),'of',r['located'],r['tested'])
    spec=dict(releases=sha(ref),policy=sha(X/'PHOTO_GRID.md'),code=sha(__file__),batches=ledger)
    if (out/'sheet.json').exists():require(spec==load(out/'sheet.json'),'different selection')
    else:save(out/'sheet.json',spec)
    if not (out/'form.json').exists():save(out/'form.json',form)
def read_rows(rows):
    require(len(rows)==4 and all(isinstance(x,str) and len(x)==6 and set(x)<=set(LETTERS+'X') for x in rows),'expect 4x6 readings')
    return ''.join(rows)
def validated(sheet,form,folder):
    require(set(sheet['batches'])==set(form),'site labels')
    result={}
    for k,v in sheet['batches'].items():
        require({r['name'] for r in v['frames']}==set(form[k]),'missing labels')
        result[k]={}
        for r in v['frames']:
            require(sha(folder/k/r['file'])==r['digest'],'record changed')
            s=read_rows(form[k][r['name']])
            require(all(t=='X'or valid for t,valid in zip(s,r['valid'])),'image exterior')
            result[k][r['name']]=s
    return result
def lock_labels(name):
    ref,sites,out=parameters(name)
    require(not (out/'labels.json').exists()and not (out/'score.json').exists(),'single label submission')
    form=load(out/'form.json');sheet=load(out/'sheet.json')
    require(sheet['code']==sha(__file__)and sheet['policy']==sha(X/'PHOTO_GRID.md') and sheet['releases']==sha(ref),'spec changed')
    answers=validated(sheet,form,out)
    save(out/'labels.json',dict(sheet=sha(out/'sheet.json'),answers=answers,time=stamp()))
    log('labelled',sha(out/'labels.json'))
def geometry(root):
    with np.load(root/'assembly/render.npz',allow_pickle=False)as v:
        ids=v['id'].tolist();i=v['index'];layer=v['layer']
        inventory=load(root/'assembly/inventory.json')
        roles={r['id']:CLASSES[r['cls']]for r in inventory if r['status']!='candidate'}
        labels=np.array([ord(roles.get(k,'G'))for k in ids],'u1')[i]
        labels[np.isin(layer,[6,8])]=ord('W')
        require(not np.any(np.isin(layer,[0,1,2,9])&(labels==ord('G'))),'missing object label')
        return v['xyz'],labels,np.asarray(load(root/'geometry/extent.json')['bounds'])[[0,2]]
def project_scene(geom,world,real,valid,points):
    xyz,labels,origin=geom
    f=local(world,origin);w,h=f[-2:]
    sel=filter_tri(xyz,f)
    tag=np.full((h,w),ord('N'),'u1');depth=np.zeros((h,w))
    if len(sel):
        depth,idx,bc=raster(camera_xyz(xyz[sel].astype(float),f),w,h,near_z=AUDIT_NEAR_M)
        ok=valid&(idx>=0);tag[ok]=labels[sel[idx[ok]]]
    building=tag==ord('B');covered=tag!=ord('N')
    edge=boundary(building,covered,depth)
    x,y=points.T
    return dict(values=''.join(chr(t)for t in tag[y,x]),frame=covered.sum()/max(1,valid.sum()),footprint=int(building.sum()),edge=hints(edge,np.minimum(distance(real).astype('d'),np.hypot(w,h))))
def scores(answer,computed):
    require(len(answer)==len(computed) and set(answer)<=set(LETTERS+'X') and set(computed)<=set(LETTERS+'N'),'invalid grid')
    pairs=[(s,t)for s,t in zip(answer,computed) if s!='X']
    mat=Counter(k+r for k,r in pairs)
    n=len(pairs);hits=sum(mat[k+k]for k in LETTERS)
    return dict(total=len(answer),valid=n,unknown=len(answer)-n,hits=hits,missing=sum(mat[k+'N']for k in LETTERS),fraction=hits/n if n else None,
                classes={k:dict(observed=sum(mat[k+t]for t in LETTERS+'N'),matched=mat[k+k],predicted=sum(mat[t+k]for t in LETTERS))for k in LETTERS},counts=dict(mat))
def marked(im,pts,truth,before,after):
    image=im.copy()
    for (x,y),t,a,b in zip(pts,truth,before,after):
        correct=t==b
        col=(172,173,186) if t=='X' else ((61,232,187) if a==t else (84,204,255)) if correct else ((244,84,62) if a==t else (254,201,47))
        cv2.circle(image,(x,y),11,(3,20,34),5,cv2.LINE_AA)
        cv2.circle(image,(x,y),11,col,3,cv2.LINE_AA)
        cv2.circle(image,(x,y),2,(255,255,255),-1)
        msg=t+'  '+a+'>'+b
        cv2.rectangle(image,(x-54,y+17),(x+54,y+48),(12,27,36),-1)
        cv2.putText(image,msg,(x-48,y+40),cv2.FONT_HERSHEY_DUPLEX,.77,col,1,cv2.LINE_AA)
    return image
def summarize(samples):
    s=''.join(r['labels']for r in samples);a,b=[''.join(r[k]['values']for r in samples)for k in ['before','after']]
    comparison=[r for r in samples if min(r['before']['edge']['count'],r['after']['edge']['count'])>=60]
    return dict(before=scores(s,a),after=scores(s,b),
                better=sum(t!='X' and t!=u and t==v for t,u,v in zip(s,a,b)),
                worse=sum(t!='X' and t==u and t!=v for t,u,v in zip(s,a,b)),
                edges=[stats([r[k]['edge']['edge3']for r in comparison])for k in ['before','after']])
def compare(name):
    ref,sites,out=parameters(name)
    info=load(out/'labels.json');sheet=load(out/'sheet.json')
    require(info['sheet']==sha(out/'sheet.json') and sheet['releases']==sha(ref),'wrong grid selection')
    require(info['answers']==validated(sheet,load(out/'form.json'),out),'judgements changed')
    require(sheet['code']==sha(__file__) and sheet['policy']==sha(X/'PHOTO_GRID.md'),'different score function')
    rows={}
    for site,run in sites.items():
        it=isolated(site,run);root,poses,batch=next(it)
        require(sha(root/'evaluation/result.json')==sheet['batches'][site]['query'],'changed PnP')
        old=geometry(path_for(site));new=geometry(root)
        data=[]
        for n,real,valid,world,pts,v in it:
            truth=info['answers'][site][n]
            a,b=[project_scene(g,world,real,valid,pts) for g in [old,new]]
            loc=out/site/(n+'-read.jpg')
            writepic(loc,marked(real,pts,truth,a['values'],b['values']),93)
            data.append(dict(name=n,labels=truth,before=a,after=b,file=loc.name,digest=sha(loc)))
        result=summarize(data)
        log(site,'matches',result['before']['hits'],result['after']['hits'],'readable',result['after']['valid'],'gains',result['better'],'losses',result['worse'])
        rows[site]=dict(frames=data,**result)
    confirm(ref)
    save(out/'score.json',dict(labels=sha(out/'labels.json'),release=sha(ref),sites=rows))
if __name__=='__main__':
    task,name=sys.argv[1:];{'prepare':prepare,'seal':lock_labels,'score':compare}[task](name)
