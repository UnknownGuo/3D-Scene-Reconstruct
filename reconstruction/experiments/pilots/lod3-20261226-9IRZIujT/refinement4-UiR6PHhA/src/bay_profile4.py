"""Audit actual wall intervals and occlusion at closed service panel centerlines."""
from bay_mount4 import *
from coverage4 import tile
def collect(label):
    root=D/'bays'/label;dst=D/'docs';src,seal=read_release(label);cards=[];lines=[]
    for k,ref in load(root/'edges.json')['rows'].items():
        rec=load(root/k/'coverage.json')
        mounts=[(u,a)for u,a in rec['choices'].items()if a['kind']in ('garage','shutter')]
        if not mounts:continue
        m,h,_=read_assembly(src,seal,k)
        for uid,a in mounts:
            f=ref['items'][uid];x,y,b,t=f.get('bounds',[40,40,200,200])
            O=np.array(a['origin']);M=np.array(a['axes']);g=local_surface(h,O,M)
            A=np.linspace((x-120)*a['W']/160,(b-120)*a['W']/160,140)
            samples=np.stack(np.meshgrid(A,[(120-j)*a['H']/160 for j in [t-8,(y+t)/2,y+8]]),-1)
            z,ids=g.sample(samples.reshape(-1,2));depth=z.reshape(3,-1);axis=g.n[ids,2].reshape(3,-1)
            with np.load(root/k/a['file'])as c:
                image=c['rgb'];arr=c['dz']
            picks=list(f.get('positions',[]))+list(range(len(image)));picks=list(dict.fromkeys(picks))
            ims=[]
            for j in picks[:3]:
                im=image[j];cv2.rectangle(im,(x,y),(b,t),(65,244,245),1)
                ims.append(cv2.resize(im,(176,154)))
            while len(ims)<3:ims.append(np.zeros_like(ims[0]))
            graph=np.full((138,528,3),22,'u1')
            cv2.line(graph,(0,68),(527,68),(90,90,90),1)
            for px,q,d in zip(np.linspace(3,524,len(A)),depth[1],axis[1]):
                if not np.isfinite(q):continue
                cv2.circle(graph,(int(px),int(np.clip(68-q*108,22,111))),1,(36,103,255)if d<.69 or abs(q)>.56 else (69,206,156),2)
            text=k+' '+uid+'  '+str(f.get('bounds','-'))
            cv2.putText(graph,text,(8,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(250,248,243),1,cv2.LINE_AA)
            cv2.putText(graph,'W=%.2f Z=%.2f...%.2f near plane %.1f%%'%(A[-1]-A[0],np.nanmin(depth),np.nanmax(depth),100*np.mean(abs(depth)<.43)),(5,131),cv2.FONT_HERSHEY_SIMPLEX,.45,(250,248,243),1,cv2.LINE_AA)
            cards.append(np.vstack([np.hstack(ims),graph]))
            print(k,uid,['%.2f'%v for v in depth[1,::10]],flush=True)
    for i in range(0,len(cards),6):
        subset=cards[i:i+6];subset+=[np.zeros_like(cards[0])]*(6-len(subset))
        cv2.imwrite(str(dst/('bay_photos%d.jpg'%(i//6))),np.vstack([np.hstack(subset[j:j+2]) for j in range(0,6,2)]))
if __name__=='__main__':collect(sys.argv[1])
