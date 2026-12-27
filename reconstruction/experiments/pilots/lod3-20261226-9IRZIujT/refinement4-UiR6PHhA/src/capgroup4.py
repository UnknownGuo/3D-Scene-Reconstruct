"""Primary patch grid for a compact audit of raised caps and frame interpretations."""
import sys,json,cv2,os
from pathlib import Path
import numpy as np
root=Path(os.environ.get('V4_WORK',Path(__file__).resolve().parents[1]));base=root/'extra'/'hardware'
def get(p):return json.loads(p.read_text())
def panels():
    h=get(base/'heights.json');idx=get(base/'detections.json')
    crops=[];windows=[]
    for k,v in h['rows'].items():
        p=base/k
        for j,r in enumerate(v['raised']):
            m=r['measurement']
            if not m:continue
            with np.load(p/r['file'])as f:b=f['pix'][:,0]
            tile=np.hstack([cv2.resize(b[i],(109,109))for i in m['positions'][:3]])
            title='%s%s %02d  %.2f m  %.2f'%(k[:2],k[-4:],j,m['profile']['top'],m['align_error'])
            tile=cv2.copyMakeBorder(tile,0,23,0,4,cv2.BORDER_CONSTANT,value=(40,44,47))
            cv2.putText(tile,title,(4,125),cv2.FONT_HERSHEY_SIMPLEX,.49,(217,235,236),1,cv2.LINE_AA)
            crops.append(tile)
        for rec in idx['rows'][k]:
            for obj in rec['accepted']:
                if obj['role']!='light': continue
                obs=get(p/'observations.json');t=obs['items'][rec['seq']]
                with np.load(p/t['file'])as f:pic=f['pix'][:,0]
                boxes=[]
                for i,img in enumerate(pic):
                    theta=np.radians(obj['angle']);U=np.array([np.cos(theta),np.sin(theta)]);V=np.array([-U[1],U[0]])
                    u,v=np.array(obj['dimensions'])*.5
                    for dx in [-u,u]:
                        for dy in [-v,v]:
                            point=t['half']+(np.array(obj['xy'])+U*dx+V*dy)/t['step']
                            cv2.circle(img,tuple(point.round().astype(int)),1,(0,255,255),-1)
                    tile=cv2.resize(img,(156,186))
                    boxes.append(tile)
                while len(boxes)<7:boxes.append(np.zeros_like(boxes[0]))
                band=cv2.copyMakeBorder(np.hstack(boxes),0,24,0,0,cv2.BORDER_CONSTANT,value=(40,44,47))
                cv2.putText(band,k+'  '+str(obj['positions']),(5,204),cv2.FONT_HERSHEY_SIMPLEX,.52,(217,235,236),1,cv2.LINE_AA)
                windows.append(band)
    while len(crops)%3:crops.append(np.zeros_like(crops[0]))
    for pos in range(0,len(crops),21):
        panel=np.vstack([np.hstack(crops[j:j+3])for j in range(pos,min(pos+21,len(crops)),3)])
        assert cv2.imwrite(str(root/'docs'/('stack'+str(pos//21)+'.jpg')),panel)
    if windows:assert cv2.imwrite(str(root/'docs/windowsall.jpg'),np.vstack(windows))
if __name__=='__main__':panels()
