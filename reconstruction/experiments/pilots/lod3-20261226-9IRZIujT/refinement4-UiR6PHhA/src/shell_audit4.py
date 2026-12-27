"""Diagnostic sheet for every building without active additions. No review inputs."""
from registry4 import *
cv2.setNumThreads(1)
def tile(img,w,h):
    arr=np.full((h,w,3),42,'u1')
    if img is None:return arr
    a,b=img.shape[:2];ratio=min(w/b,h/a);ww=max(1,round(b*ratio));hh=max(1,round(a*ratio))
    j=(h-hh)//2;i=(w-ww)//2
    arr[j:j+hh,i:i+ww]=cv2.resize(img,(ww,hh),interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_CUBIC)
    return arr
def status(k):
    q=DATA/k;meta=load(q/'facades.json')
    walls=load(q/'openings.json')['groups'];sides=load(q/'fronts.json')
    peaks=load(q/'equipment.json')['candidates'];facts=load(q/'roof.json')
    m=max(meta,key=lambda f:f['visible']*f['w']*f['h'],default=None)
    area=max([r['visible']for r in meta]or[0])
    return dict(key=k,walls=len(walls),volumes=len(peaks),coverage=area,readable=len(sides),side=m['i']if m else None)
def work(items):
    out=[];shots=[]
    for k in items:
        q=DATA/k;d=status(k);out.append(d)
        img=cv2.imread(str(q/'survey.png'));t=d['side'];side=cv2.imread(str(q/('side%d.png'%t)))if t is not None else None
        sheet=np.vstack([tile(img,212,145),tile(side,212,76)])
        caption='%s %s  %d%%  %d:%d'%(k[:2],k[-4:],100*d['coverage'],d['walls'],d['volumes'])
        sheet=cv2.copyMakeBorder(sheet,0,22,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
        cv2.putText(sheet,caption,(10,237),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,254,200),1,cv2.LINE_AA)
        shots.append(sheet)
    for i in range(0,len(shots),24):
        group=shots[i:i+24]
        while len(group)<24:group.append(np.zeros_like(shots[-1]))
        panel=np.vstack([np.hstack(group[j:j+6]) for j in range(0,24,6)])
        cv2.imwrite(str(D/'docs'/('unrepresented%d.jpg'%(i//24))),panel)
    commit(D/'docs'/'unrepresented.json',out)
    print('unrepresented',len(out),'facades',Counter(a['readable']for a in out),'facade candidates',sum(a['walls']>0 for a in out),'volumes',sum(a['volumes']>0 for a in out))
if __name__=='__main__':
    release=load(D/'delivery/envelope/locked.json');work([k for k,d in release['keys'].items()if not d['active']])
