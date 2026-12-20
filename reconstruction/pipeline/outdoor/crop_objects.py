"""Internal witness sheet. Only modelling views are opened."""
from evidence_tools import *
def crop(q,center,span=12,tall=False):
    rows=[]
    for n,v in q.fs.items():
        f=local(v,q.o);R,t,C,K,w,h=f
        uvz=camera_xyz(np.atleast_2d(center),f)[0]
        x,y,z=uvz
        if not (x>10 and y>10 and x<w-10 and y<h-10 and z>2):continue
        rad=round(min(min(w,h)*.45,K[0,0]*span*.5/z))
        if rad<17:continue
        safe=np.clip(min(x,y,w-x,h-y)/rad,.2,1)
        unit=norm(C-center)
        score=(.5*unit[2]+.5)*safe**2*rad
        rows.append((score,n,int(x),int(y),rad,unit))
    sel=[]
    for _ in range(min(2,len(rows))):
        item=max(rows,key=lambda t:t[0]*(1+min([np.linalg.norm(t[-1]-r[-1]) for r in sel],default=0.)*2.15))
        sel.append(item);rows.remove(item)
    img=[];refs=[]
    for _,name,x,y,r,u in sel:
        a=read_input(q,name);p=cv2.copyMakeBorder(a,r,r,r,r,cv2.BORDER_CONSTANT,value=(240,240,240))[y:y+2*r,x:x+2*r]
        pic=cv2.resize(p,(218,218),interpolation=cv2.INTER_AREA if r>110 else cv2.INTER_CUBIC)
        cv2.rectangle(pic,(103,103),(115,115),(255,182,50),1)
        img.append(pic);refs.append(name)
    while len(img)<2:img.append(np.full((218,218,3),240,'u1'))
    return np.hstack(img),refs
def sheet(root,kind,limit):
    q=Scene(root,False);out=root/'diagnostics';out.mkdir(exist_ok=True)
    arr=load(root/'assembly/inventory.json')
    rows=[];records=[]
    if kind=='water':
        a=arrays(root/'assembly/land.npz');mask=a['w']>0
        labels,n=nd.label(mask)
        for i in np.argsort(-np.bincount(labels.ravel())[1:])[:limit]+1:
            y,x=np.where(labels==i)
            k=np.argmin((x-np.median(x))**2+(y-np.median(y))**2)
            pt=np.array([x[k]*.5+.25,y[k]*.5+.25,a['level'][y[k],x[k]]])
            img,refs=crop(q,pt,span=np.clip(np.sqrt(len(x))*.82,13.,80.))
            rows.append(img);records.append(dict(id=int(i),center=pt,refs=refs,cells=len(x)))
    else:
        selected=[t for t in arr if t['cls']==kind]
        if len(selected)>limit:selected=[selected[i] for i in np.linspace(0,len(selected)-1,limit).round().astype(int)]
        for o in selected:
            key=o['id'];pt=np.r_[o['center'],o['top']-.33*(o['top']-o['bottom'])]
            w=max(o.get('radii',[.45]))*4
            if kind=='building':w=max(orient(sh.from_geojson(o['polygon']))[-1])*2.6
            img,refs=crop(q,pt,max(11.,w))
            rows.append(img);records.append(dict(id=key,center=pt,refs=refs,status=o['status']))
    if not rows:log('nothing to inspect',kind);return
    for v,r in zip(rows,records):
        txt=str(r['id'])+' '+r['refs'][0] if r['refs'] else str(r['id'])
        cv2.rectangle(v,(0,0),(160,20),(15,28,37),-1)
        cv2.putText(v,txt,(6,14),cv2.FONT_HERSHEY_SIMPLEX,.42,(247,248,251),1,cv2.LINE_AA)
    if len(rows)>1:
        if len(rows)%2:rows.append(np.full_like(rows[0],240))
        grid=np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)])
    else:grid=rows[0]
    writepic(out/(kind+'-audit.jpg'),grid)
    save(out/(kind+'-audit.json'),records)
if __name__=='__main__':
    for kind in sys.argv[3:]:sheet(path_for(*sys.argv[1:3]),kind,12)
