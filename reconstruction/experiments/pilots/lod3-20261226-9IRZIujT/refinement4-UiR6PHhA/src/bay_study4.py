"""Evaluate whether independently observed wide service bays are mountable on imperfect staggered facade faces.
Observation only, using registered facade strips. No adjustment to any locked model.
"""
from frames4 import *
from ownership4 import read_release,read_assembly,write
from registry4 import *
from bases4 import base
from coverage4 import tile
from pathlib import Path
import warnings
def initial(k,m):
    q=DATA/k;ar=load(q/'openings.json')
    need(digest(q/'openings.json')==m['inputs']['openings.json']and digest(q/'fronts.json')==ar['source'],'facade registration')
    prior={r['candidate']:r['reason']for r in m['rejected']if r['candidate'].startswith('face')}
    occupied=set(o['candidate'] for o in m['objects'] if o['active'])
    source=load(q/'input_lock.json')
    need(digest(q/'input_lock.json')==m['inputs']['input_lock.json']and source['key']==k and m['modeling_only']and not m['formal'],'primary only')
    faces={}
    for i,o in enumerate(ar['groups']):
        if o['kind']not in ('shutter','garage','door','window')or o['confidence']<62:continue
        j=o['side'];uid='face%d_%d'%(j,i)
        if not any(s==uid or s.startswith(uid+'_')for s in prior):continue
        if j not in faces:
            for ext in ['.npz','.png']:
                n='side'+str(j)+ext
                need(source['files'][n]==digest(q/n),'changed facade')
            faces[j]=Wall(q,j,base(k))
        face=faces[j]
        try:groups=face.group(o)
        except ValueError:continue
        for t,(rect,desc)in enumerate(groups):
            name=uid+'_'+str(t)
            if name not in prior or name in occupied or 'gate_'+name in occupied:continue
            if prior[name]not in ('wall discontinuity','multiple wall depths','corner off host','occluded wall'):continue
            yield face,o,dict(id=name,rect=rect,desc=desc,original=prior[name])
def profile(face,record):
    x,y,b,t=record['rect'];f=face.face[y:t,x:b]
    Z=face.wall[y:t,x:b];ok=face.valid[y:t,x:b]&face.lock[y:t,x:b]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        line=np.nanmedian(Z,axis=0)
        z=np.nanmedian(line)
        levels=np.nanpercentile(line,[1,5,95,99])
        variation=np.nanmax(abs(line-z))
        coverage=np.isfinite(Z).mean()
        spread=np.nanpercentile(Z,98,axis=0)-np.nanpercentile(Z,2,axis=0)
        samples=np.nanmedian(np.where(np.isfinite(Z),Z,np.nan),0)
    if not np.isfinite(z):return
    return dict(coverage=coverage,visible=ok.mean(),width=Z.shape[1]*face.step,height=Z.shape[0]*face.step,
                witnesses=np.unique(face.ids[y:t,x:b][ok]),vertical=float(np.nanmax(spread)),range=levels[2]-levels[1],
                bounds=levels[3]-levels[0],depth=samples-z)
def picture(k,face,obs,record,result):
    img=face.photo.copy();a,b,c,d=map(int,record['rect'])
    cv2.rectangle(img,(a,b),(c,d),(255,220,70),1)
    panel=tile(img,425,139);H,W=panel.shape[:2]
    diag=np.zeros((120,W,3),'u1');mid=63
    x=np.linspace(5,W-5,len(result['depth']));v=result['depth']
    cv2.line(diag,(0,mid),(W,mid),(65,65,73),1)
    for x1,h in zip(x,v):
        if np.isfinite(h):
            cv2.circle(diag,(int(x1),int(np.clip(mid-h*89,10,108))),1,(50,188,255),2)
    s='%s %s %s %.1fx%.1f'%(k,record['id'],obs['kind'],result['width'],result['height'])
    tail='obs %.2f cover %.2f span %.2f z%.2f'%(result['visible'],result['coverage'],result['bounds'],result['vertical'])
    cv2.putText(diag,s,(4,15),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(diag,tail,(4,115),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    return np.vstack([panel,diag])
def run(label):
    src,seal=read_release(label);cards=[];rows=[]
    for k,entry in seal['keys'].items():
        need(digest(src/k/'assembly.json')==entry['assembly'],'changed primary frame')
        m=load(src/k/'assembly.json')
        for face,o,r in initial(k,m):
            info=profile(face,r)
            if not info:continue
            rows.append(dict(key=k,uid=r['id'],kind=o['kind'],confidence=o['confidence'],**info))
            cards.append(picture(k,face,o,r,info))
    for i in range(0,len(cards),12):
        group=cards[i:i+12];group+=[np.zeros_like(cards[0])]*(12-len(group))
        cv2.imwrite(str(D/'docs'/('bay_study%d.jpg'%(i//12))),np.vstack([np.hstack(group[j:j+3])for j in range(0,12,3)]))
    for r in rows:r.pop('depth')
    write(D/'docs/bay_study.json',rows);print('Inspected mounts',len(rows))
if __name__=='__main__':run(sys.argv[1])
