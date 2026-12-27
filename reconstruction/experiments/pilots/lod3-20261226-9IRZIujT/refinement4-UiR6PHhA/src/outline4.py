"""Test a rectangular frame against converging roof edges, using primary photos only."""
import numpy as np,cv2,json,os
from pathlib import Path
cv2.setNumThreads(1)
def lines(t,measurement,pixels,valid):
    out=[]
    for view in measurement['edge_views']:
        j=view['j'];color=pixels[j,0];keep=valid[j,0]
        # Warp each measured outline to width and height 80 pixels with a 40-pixel margin.
        y,x=np.mgrid[-80:81,-80:81]*.0125
        w,h=view['size'];q=np.radians(view['angle']);c=np.array(t['half'])+np.array(view['xy'])/t['step']
        xx=c[0]+(np.cos(q)*x*w-np.sin(q)*y*h)/t['step']
        yy=c[1]+(np.sin(q)*x*w+np.cos(q)*y*h)/t['step']
        uv=np.stack([xx,yy],-1).astype('f')
        v=cv2.remap(color,uv,None,cv2.INTER_LINEAR)
        ok=cv2.erode(cv2.remap(keep.astype('u1'),uv,None,cv2.INTER_NEAREST),np.ones((3,3),'u1')).astype(bool)
        # Use independent rows. A local color boundary should stay near each of the expected long sides.
        a=cv2.GaussianBlur(v.astype('f'),(5,5),1.18)
        if w>h:a=a.transpose(1,0,2);ok=ok.T
        tests=[]
        for band in (slice(49,65),slice(72,88),slice(95,111)):
            L=np.median(a[band],0);mask=ok[band].mean(0)>.75
            center=L[72:88].mean(0);ends=np.r_[L[8:28][mask[8:28]],L[133:153][mask[133:153]]]
            if len(ends)<14:tests.append([0.,0.,0]);continue
            contrast=np.linalg.norm(center-np.median(ends,0))/np.sqrt(3.)
            change=np.linalg.norm(L[12:]-L[:-12],axis=1)/np.sqrt(3.)
            score=np.pad(change*(mask[12:]&mask[:-12]),(6,6))
            tests.append([float(contrast),float(max(score[29:52])),float(max(score[109:132]))])
        tests=np.asarray(tests)
        score=np.minimum(tests[:,1],tests[:,2])
        out.append(dict(j=j,score=score.tolist(),contrast=tests[:,0].tolist(),valid=bool(min(score)>=11 and np.median(score)>=16)))
    return out
if __name__=='__main__':
    root=Path(os.environ.get('V4_WORK',Path(__file__).resolve().parents[1]))/'extra/hardware'
    for k,obs in json.loads((root/'detections.json').read_text())['rows'].items():
        for rec in obs:
            for m in rec['accepted']:
                if m['role']!='light':continue
                t=json.loads((root/k/'observations.json').read_text())['items'][rec['seq']]
                f=np.load(root/k/t['file'])
                print(k,[(np.round(s['score']).astype(int).tolist(),s['valid']) for s in lines(t,m,f['pix'],f['valid'])])
