"""Primary-view support for small, low-relief additions on fixed LoD2.2 hosts.
No retroactive changes to existing geometry, projection metrics or camera role.
Distances are metres. View agreement is a support count, not an accuracy estimate.
"""
from registry4 import *
from rays4 import length,unit,left
from ownership4 import write
import math,itertools,warnings
import numpy as np,cv2
from scipy.ndimage import maximum_filter
cv2.setNumThreads(1)
def range_dir(frames,ids):
    p=np.array([frames[j]['dir']for j in ids])
    return float(length(p[:,None]-p[None]).max()) if len(p)>1 else 0.
def supported(frames,ids,n=3,spread=.25):
    return len(set(ids))>=n and range_dir(frames,ids)>=spread
def grant(frames,ids):
    return dict(positions=list(map(int,ids)),frame_ids=[int(frames[j]['i'])for j in ids],angular_baseline=range_dir(frames,ids))
def ridge(t,frames,rgb,valid):
    s=t['step'];scores=[];halfx,halfy=t['half']
    cut=max(2,round(.30/s))
    for j,(im,mask)in enumerate(zip(rgb[:,0],valid[:,0])):
        im=im[:,cut:-cut];mask=mask[:,cut:-cut]
        h,w=mask.shape
        I=cv2.GaussianBlur(im.astype('f'),(0,0),.115/s,sigmaY=.026/s)
        n=round(.065/s);span=round(.174/s)
        # Compare bands either side of a candidate seam, never compare to a black mask.
        good=cv2.erode(mask.astype('u1'),np.ones((2*n+3,2*n+3),'u1')).astype(bool)
        ranks=[]
        for i in range(halfy-span,halfy+span+1):
            if good[i].mean()<.69:continue
            difference=length(I[i+n]-I[i-n])/np.sqrt(3)
            loc=abs((i-halfy)*s)
            live=(difference>11)&good[i]
            med=float(np.median(difference[good[i]]))
            frac=float(live.mean())
            fit=med*(.25+.75*frac)*np.exp(-.5*(loc/.165)**2)
            ranks.append((fit,med,frac,(i-halfy)*s))
        if not ranks:continue
        score,contrast,share,distance=max(ranks)
        if score>=10. and share>.55 and contrast>=14.:
            scores.append((j,contrast,share,distance,score))
    if len(scores)<3:return [],'no continuous line in three views'
    # Reject an apparent line whose cross-ridge position changes with the camera.
    sample=max(([b for b in scores if abs(b[3]-a[3])<.13]for a in scores),key=lambda q:(len(q),sum(t[-1] for t in q)))
    ids=[o[0] for o in sample]
    if not supported(frames,ids):return [],'no separated views of the same line'
    offset=float(np.median([x[3]for x in sample]))
    if abs(offset)>.137:return [],'line offset from geometric seam'
    return [dict(grant(frames,ids),role='ridge',edge_offset=offset,line_support=sample,
                 interpretation='two downward roof faces and a persistent primary seam, covering inferred')],''
def peaks(img,valid,s):
    src=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')
    # A short hood has two-dimensional contrast. Long shadow edges are deliberately weak.
    base=cv2.GaussianBlur(src,(0,0),.062/s)
    rad=round(.265/s)
    strength=np.zeros_like(base)
    for sign in [1,-1]:
        bars=[]
        for dx,dy in [(1,0),(0,1),(.72,.72),(.72,-.72)]:
            shift=(round(dy*rad),round(dx*rad))
            pair=(np.roll(base,shift,(0,1))+np.roll(base,(-shift[0],-shift[1]),(0,1)))*.5
            bars.append(sign*(base-pair))
        z=np.sort(bars,axis=0)
        magnitude=np.maximum(0.,.43*z[1]+.42*z[2]+.15*z[0])
        strength=np.where(magnitude>np.abs(strength),magnitude*sign,strength)
    usable=cv2.erode(valid.astype('u1'),np.ones((2*rad+3,2*rad+3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return strength*usable
def diameter(img,m,q,sign,s):
    x,y=map(int,q)
    r0=max(2,round(.09/s));r1=max(3,round(.38/s))
    if min(x,y,img.shape[1]-1-x,img.shape[0]-1-y)<=r1:return None
    block=img[y-r1:y+r1+1,x-r1:x+r1+1]
    active=m[y-r1:y+r1+1,x-r1:x+r1+1]
    if active.mean()<.8:return None
    g=cv2.cvtColor(block,cv2.COLOR_BGR2GRAY).astype('f')
    inner=g[r1-r0:r1+r0+1,r1-r0:r1+r0+1]
    near=float(np.median(inner));far=float(np.median(g[active]))
    if sign*(near-far)<9:return None
    ok=((g-far)*sign>.46*abs(near-far))&active
    n,c,stats,centers=cv2.connectedComponentsWithStats(ok.astype('u1'))
    i=c[r1,r1]
    if i==0:return None
    x0,y0,w,h,count=stats[i]
    if min(w,h)*s<.105 or max(w,h)*s>.69 or count<.34*w*h:return None
    return float(math.sqrt(count)*s)
def rows(t,frames,images,valid):
    span,width=t['nominal'];s=t['step'];hx,hy=t['half']
    if span>31 or width>1.65:return [],'dispersed guesses'
    counts=sorted(set(int(i['count'])for i in t['hints']if 3<=i['count']<=14))
    if not counts:return [],'no narrow repetitive row'
    best=None
    for h,z in enumerate(t['heights']):
        imgs=images[:,h];masks=valid[:,h]
        responses=np.asarray([peaks(rgb,m,s)for rgb,m in zip(imgs,masks)])
        for sign in [-1,1]:
            data=responses*sign
            consensus=maximum_filter(data,(1,5,5))
            med=np.median(consensus,axis=0)
            score=med*.55+np.median(data,axis=0)*.45
            ys,xs=np.where((maximum_filter(score,(13,13))==score)&(score>10.))
            if len(xs)<3:continue
            cand=[]
            for y,x in zip(ys,xs):
                if abs(y-hy)*s>max(.37,min(.69,width*.70))or abs(x-hx)*s>span*.5+.27:continue
                sup=np.flatnonzero(consensus[:,y,x]>max(8.,score[y,x]*.42))
                if not supported(frames,sup):continue
                positions=[]
                for j in sup:
                    patch=data[j,y-4:y+5,x-4:x+5]
                    v,u=np.unravel_index(np.argmax(patch),patch.shape)
                    positions.append([x+u-4,y+v-4])
                center=np.median(positions,0);disagreement=float(np.median(length(np.array(positions)-center))*s)
                diam=[diameter(imgs[j],masks[j],p,sign,s)for j,p in zip(sup,positions)]
                good=[d for d in diam if d is not None]
                if len(good)<2:continue
                d=float(np.median(good))
                if not .122<d<.545:continue
                sel=(center-[hx,hy])*s
                strength=float(score[y,x])*(.75+.25*len(sup)/len(frames))*np.exp(-disagreement/.13)
                cand.append(dict(grant(frames,sup),role='hood',xy=sel,diameter=d,height=z,layer=h,
                    contrast=float(score[y,x]),strength=strength,registration=disagreement,polarity=sign))
            if len(cand)<3:continue
            cand=sorted(cand,key=lambda c:c['xy'][0])
            for n in counts:
                dx=(span-.33)/(n-1);slots=np.linspace(-.5,.5,n)*(span-.33)
                if dx<.64 or dx>4.6:continue
                hit=[]
                for u in slots:
                    items=[x for x in cand if abs(x['xy'][0]-u)<min(.57,.32*dx)]
                    if items:hit.append(max(items,key=lambda a:a['strength']*np.exp(-.5*((a['xy'][0]-u)/.37)**2)))
                if len(hit)<max(3,math.ceil(n*.70)):continue
                xx,yy=np.array([x['xy']for x in hit]).T;beta,offset=np.polyfit(xx,yy,1)
                if abs(beta)>.13:continue
                typical=np.median([e['diameter']for e in hit])
                hit=[e for e in hit if abs(e['xy'][1]-e['xy'][0]*beta-offset)<.168 and .59<e['diameter']/typical<1.67]
                if len(hit)<max(3,math.ceil(n*.70)):continue
                dd=np.diff([e['xy'][0] for e in hit])
                if max(abs(dd/dx-np.rint(dd/dx)))>.235:continue
                quality=len(hit)*19+sum(min(2.5,np.log1p(e['strength']/10.))for e in hit)-abs(z-.16)
                if not best or quality>best[0]:best=(quality,hit,n,typical)
    if not best:return [],'no repeated small high-contrast objects at stable positions'
    quality,hit,n,typical=best
    for obj in hit:
        obj.update(row_count=len(hit),predicted=n,pitch_diameter=typical,
             interpretation='regular separated roof caps, enclosed flashing geometry and vent use inferred')
    return hit,''
def light(t,frames,rgb,valid):
    s=t['step'];w,h=t['nominal'];hx,hy=t['half']
    if min(w,h)<.23 or max(w,h)>2.37 or max(w,h)>3.25*min(w,h):return [],'non-window proportions'
    support=[]
    # Detect all four boundaries on each individual frame after roof rectification.
    for j,(raw,mask)in enumerate(zip(rgb[:,0],valid[:,0])):
        best=None
        if mask.mean()<.48:continue
        for angle in (0.,-8.,8.,-16.,16.):
            M=cv2.getRotationMatrix2D((int(hx),int(hy)),angle,1.)
            size=raw.shape[1],raw.shape[0]
            im=cv2.GaussianBlur(cv2.warpAffine(raw,M,size).astype('f'),(5,5),1.2)
            confidence=cv2.erode(cv2.warpAffine(mask.astype('u1'),M,size),np.ones((7,7),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            sides=[];values=[]
            for x,image,ok,c,b,along,transverse in [(0,im,confidence,hx,hy,w,h),(1,im.transpose(1,0,2),confidence.T,hy,hx,h,w)]:
                seg=round(transverse*.28/s);m=image[b-seg:b+seg+1]
                trend=length(m[:,6:]-m[:,:-6])/np.sqrt(3)
                edges=np.pad(trend,((0,0),(3,3)))*ok[b-seg:b+seg+1]
                gradient=np.median(edges,0)*.69+np.mean(edges.clip(0,85),0)*.31
                coord=(np.arange(len(gradient))-c)*s
                for sign in [-1,1]:
                    loc=sign*along*.5
                    dev=abs(coord-loc)
                    prior=np.exp(-.5*(dev/min(.24,.16*along+.101))**2)
                    choice=gradient*prior*((coord*sign>max(.046,along*.085))&(dev<min(.39,.51*along)))
                    k=int(np.argmax(choice));sides.append(coord[k]);values.append(choice[k])
            a,b,c,d=sides;W,H=b-a,d-c
            if min(values)<7 or np.median(values)<16 or min(W,H)<.21 or min(W/w,H/h)<.55 or max(W/w,H/h)>1.48:continue
            score=float(np.mean(np.minimum(values,70))+min(values)-abs(angle)*.22)
            phi=np.radians(angle);U=np.array([np.cos(phi),np.sin(phi)])
            center=U*((a+b)*.5)+left(U)*((c+d)*.5)
            if best is None or score>best['score']:best=dict(j=j,angle=angle,xy=center,size=np.array([W,H]),score=score,edges=values)
        if best:support.append(best)
    if len(support)<2:return [],'fewer than two complete frame outlines'
    def agree(a,b):
        return length(a['xy']-b['xy'])<.205 and max(abs(np.log(a['size']/b['size'])))<.39 and abs(a['angle']-b['angle'])<=16.1
    sample=max(([y for y in support if agree(x,y)]for x in support),key=lambda l:(len(l),sum(a['score']for a in l)))
    ids=[a['j']for a in sample];two=len({a['source']for a in t['hints']})>=2
    if not supported(frames,ids,2 if two else 3,.22):return [],'corners drift between views'
    center=np.median([a['xy']for a in sample],0);wh=np.median([a['size']for a in sample],0);angle=np.median([a['angle']for a in sample])
    if min(wh)<.292 or max(wh)>2.30 or max(wh)/min(wh)>2.66:return [],'nonphysical aperture dimensions'
    if not two and (max(o['confidence']for o in t['hints'])<76 or len(ids)<4):return [],'single label lacks repeated support'
    return [dict(grant(frames,ids),role='light',xy=center,dimensions=wh,angle=angle,edge_views=sample,
                 interpretation='consistent rectangular framed roof panel, skylight use inferred')],''
def process(label):
    root=D/'extra'/label
    listing=load(root/'index.json');catalog={};total=Counter();kept=Counter()
    for k,sha in listing['rows'].items():
        d=root/k;receipt=d/'observations.json'
        need(digest(receipt)==sha,'photo receipts changed')
        source=load(receipt);frames=source['frames']
        decisions=[]
        for t in source['items']:
            role=t['role'];total[role]+=1
            if 'file' not in t:
                decisions.append(dict(seq=t['seq'],accepted=[],reason=t['deny']));continue
            f=d/t['file'];need(digest(f)==t['sha'],'evidence drift')
            with np.load(f)as info:found,reason={'ridge':ridge,'light':light,'row':rows}[role](t,frames,info['pix'],info['valid'])
            decisions.append(dict(seq=t['seq'],accepted=found,reason=reason))
            kept[role]+=len(found)
            records=[(np.round(o.get('xy',[]),2).tolist(),round(o.get('diameter',o.get('edge_offset',0)),3),len(o['frame_ids'])) for o in found]
            print(k,t['seq'],role,len(found),reason or records,flush=True)
        catalog[k]=decisions
    write(root/'detections.json',dict(source=digest(root/'index.json'),rows=catalog,total=total,retained=kept))
    print(total,kept)
if __name__=='__main__':process(sys.argv[1])
