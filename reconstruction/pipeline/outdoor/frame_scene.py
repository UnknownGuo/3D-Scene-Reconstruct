"""Fit landscape workspaces to the actual mapped area without assuming a fixed scene size."""
from coreio import *
def choose(root):
    out=root/'assembly'
    with np.load(out/'land.npz') as a:
        y,x=np.where((a['src']>0)|(a['w']>0))
        require(len(y)>0,'empty surface')
        z=np.where(a['src'][y,x]>0,a['h'][y,x],a['level'][y,x])
    require(np.isfinite(z).all(),'non finite elevation')
    pts=np.stack([x+.5,y+.5,z*2],-1)[::max(1,len(x)//30000)]*.5
    corners=[]
    for q in load(out/'inventory.json'):
        if q['status']=='candidate':continue
        if 'top' in q:corners.append([*q['center'],q['top']])
    if corners:pts=np.concatenate([pts,corners])
    c=pts-np.median(pts,0)
    options=[]
    for a in range(-90,90,5):
        th=np.radians(a);u=c[:,0]*np.cos(th)+c[:,1]*np.sin(th);v=c[:,1]*np.cos(th)-c[:,0]*np.sin(th)
        for el in [41,47,53,59]:
            e=np.radians(el);p=v*np.sin(e)+c[:,2]*np.cos(e)
            dx,dy=np.ptp(u),np.ptp(p)
            score=np.sin(e)**.66/max(dx,dy*1.73)**2*(1-abs(48-el)*.012)*(1-.03*np.cos(4*th))
            options.append(dict(bearing=a,elevation=el,score=score,span=[dx,dy]))
    save(out/'camera.json',dict(chosen=max(options,key=lambda x:x['score']),algorithm='landscape framing by projected extent'))
if __name__=='__main__':choose(path_for(*sys.argv[1:]))
