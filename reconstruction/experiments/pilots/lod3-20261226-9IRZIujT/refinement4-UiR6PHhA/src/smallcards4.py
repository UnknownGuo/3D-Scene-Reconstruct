"""Display private, rectified primary-only diagnostic pairs before component estimation."""
import os,hashlib,json,cv2,numpy as np,sys
from pathlib import Path
root=Path(os.environ.get('V4_WORK',Path(__file__).resolve().parents[1]));base=root/'extra'/'hardware'
def summary():
    rows={'ridge':[],'light':[],'row':[]}
    for f in sorted(base.glob('*/*/observations.json')):
        rec=json.loads(f.read_text())
        for t in rec['items']:
            if not t.get('file'):continue
            p=f.parent/t['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==t['sha']
            kind=t['role'];k=rec['key']
            with np.load(p)as data:
                j=1 if kind=='row' else 0
                im=data['pix'][:,j]
                order=np.argsort(-data['valid'][:,j].mean((1,2)))[:2]
            frames=im[order].copy();h,w=frames.shape[1:3];step=t['step']
            if kind=='light':
                for shot in frames:
                    dx,dy=np.round(np.array(t['nominal'])/step*.5).astype(int)
                    for i in [-1,1]:
                        for j in [-1,1]:
                            p=(w//2+i*dx,h//2+j*dy)
                            cv2.circle(shot,p,2,(0,232,246),-1)
                frame=np.hstack([cv2.resize(x,(140,142),interpolation=cv2.INTER_LINEAR) for x in frames])
            else:
                ww=504 if kind=='row'else 425;hh=74 if kind=='row'else 62
                frame=np.vstack([cv2.resize(x,(ww,hh),interpolation=cv2.INTER_LINEAR)for x in frames])
            label=k[:2]+k[-4:]+'/'+str(t['seq'])+'  '+','.join(str(a['confidence'])for a in t['hints'][:3])
            tail='%.2f x %.2f'%(w*step,h*step)
            frame=cv2.copyMakeBorder(frame,0,43,0,3,cv2.BORDER_CONSTANT,value=(41,45,44))
            cv2.putText(frame,label,(3,len(frame)-23),cv2.FONT_HERSHEY_SIMPLEX,.54,(191,232,226),1,cv2.LINE_AA)
            cv2.putText(frame,tail,(3,len(frame)-5),cv2.FONT_HERSHEY_SIMPLEX,.51,(226,226,228),1,cv2.LINE_AA)
            rows[kind].append(frame)
    for k,r in rows.items():
        if not r:continue
        columns=2 if k=='row'else 4 if k=='light'else 3
        print(k,len(r),flush=True)
        while len(r)%columns:r.append(np.zeros_like(r[0]))
        for pos in range(0,len(r),columns*6):
            pic=np.vstack([np.hstack(r[i:i+columns])for i in range(pos,min(len(r),pos+columns*6),columns)])
            assert cv2.imwrite(str(root/'docs'/('quick_'+k+str(pos//(columns*6))+'.jpg')),pic)
if __name__=='__main__':summary()
