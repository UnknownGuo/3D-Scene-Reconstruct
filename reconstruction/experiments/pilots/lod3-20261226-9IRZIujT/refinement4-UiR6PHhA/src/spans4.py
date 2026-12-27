"""Check each edge hypothesis in two or more source photos on three distinct height planes.
Surface markings that align at the lower terrace cannot support a top web."""
from canopy4 import *
from scipy.signal import find_peaks
from quick import gallery
def sources(g,cams,z,Y):
    mat=g['mat'];lo=g['lo'];s=g['step'];h,w=g['orig'].shape[:2]
    y,x=np.mgrid[Y[0]:Y[1],:w]
    xy=(np.stack([x,y],2)*s+lo)@mat.T
    world=np.dstack((xy,np.full(x.shape,z)))
    result=[]
    grid=world[np.ix_([0,0,-1,-1],[0,-1,-1,0])][np.arange(4),np.arange(4)]
    target=np.float32([[0,0],[w-1,0],[w-1,len(y)-1],[0,len(y)-1]])
    for f,C in cams:
        if f['dir'][2]<.35:continue
        uv,z0=views.project(C,grid)
        warp=cv2.getPerspectiveTransform(uv.astype('f'),target)
        image=cv2.warpPerspective(C['rgb'],warp,(w,len(y)),borderValue=(0,0,0))
        if (image>0).mean()<.045:continue
        result.append((f['i'],image,np.array(f['dir'])))
    return result
def contrasts(images,step):
    X=np.stack([cv2.cvtColor(o[1],cv2.COLOR_BGR2GRAY).astype('f')for o in images])
    N,H,W=X.shape
    x=np.arange(W)
    allscores=[];quant=[]
    for w in [.11,.16,.215,.28,.36]:
        p=round(w/step*.74)+1;left=X[:,:,np.clip(x-p,0,W-1)];right=X[:,:,np.clip(x+p,0,W-1)]
        ok=((X>1)&(left>1)&(right>1))
        strength=np.minimum(X-left,X-right)
        rate=((strength>14)&ok).mean(1)
        s=(np.clip(strength,0,112)*ok).mean(1)
        snap=np.maximum.reduce([np.roll(s,i,1)for i in [-1,0,1]])
        # Need two different photos. Sparse patches are not allowed to dominate.
        joint=np.sort(snap,0)[-2:].mean(0)*.54+np.sort(snap,0)[-2]*.46
        allscores.append(joint-.9*abs(.20-w)/.1);quant.append((X,w,s,rate,snap))
    return np.max(allscores,0),np.argmax(allscores,0),quant
def check(k):
    m=DATA/k;dest=D/'roofstudy'/k;g,receipt=priors(k)
    c=load(m/'physical_deck.json');d=c['deck'];shape=sh.from_geojson(d['cut']);s=float(g['step']);h,w=g['orig'].shape[:2]
    boxes=[a['bbox']for a in receipt['outline']['outer']if len(a['bbox'])==4 and a['feature']=='recessed_terrace']
    cams=list(primary(m,False));checks=[]
    for idx,box in enumerate(boxes):
        x,y,b,t=np.rint(np.array(box)*[w,h,w,h]*.001).astype(int)
        Y=[int(y+.09*(t-y)),int(t-.06*(t-y))]
        if (Y[1]-Y[0])*s<1.55 or d['top']-d['floor']['z']<1.75:continue
        frames=sources(g,cams,d['top'],Y)
        if len(frames)<2:continue
        v,choose,qualities=contrasts(frames,s)
        profile=[]
        for level in [d['top']-.69,(d['top']+d['floor']['z'])*.5,d['floor']['z']]:
            u=sources(g,cams,level,Y)
            if len(u)<2:continue
            score,_,_=contrasts(u,s);profile.append(score)
        selected=[]
        peaks=find_peaks(v,distance=max(1.,round(.61/s)),height=10.5)[0]
        for j in peaks:
            if j<x or j>b:continue
            gray,width,S,rate,snap=qualities[choose[j]]
            a=int(np.argmax(v[max(0,j-3):min(w,j+4)])+max(0,j-3))
            view_ids=np.flatnonzero((snap[:,a]>7)&(np.maximum.reduce([rate[:,a+l]for l in (-1,0,1)])>.31))
            if len(view_ids)<2:continue
            coords=(np.array([j,(t+y)*.5])*s+g['lo'])@g['mat'].T
            if not shape.contains(Point(coords)):continue
            together=np.stack([frames[l][2]for l in view_ids]);baseline=max(np.linalg.norm(together[:,None]-together[None,:],axis=-1).ravel())
            score=float(v[j])
            rival=max([float(np.max(a[j-2:j+3]))for a in profile]+[0.])
            candidate=dict(center=coords,coordinate=[int(j),int(y),int(t)],x=int(j),thickness=width,score=score,span=float((t-y)*s),
                other_levels=rival,cameras=[int(frames[l][0])for l in view_ids],baseline=baseline)
            selected.append(candidate)
        print(k,idx,'lines',[(t['x'],round(t['score']),round(t['other_levels']),len(t['cameras']),round(t['baseline'],2))for t in selected])
        # Rectified strips per camera, without composite texture or inpainting.
        shots=[]
        for i,img,_ in frames:
            for t in selected:
                a=int(t['x']);cv2.line(img,(a,1),(a,7),(0,210,245),3)
                cv2.line(img,(a,len(img)-1),(a,len(img)-7),(0,210,245),3)
            shots.append((str(i),img))
        gallery(shots,dest/('strips%d.jpg'%idx),1,1000,max(109,round(1000*(Y[1]-Y[0])/w)+25))
        checks+=selected
    write(dest/'crossings.json',dict(rows=checks,sky=digest(dest/'outline.json')))
if __name__=='__main__':
    for k in (sys.argv[1:]or terraces()):check(k)
