"""Cross-check roof height and localize raised rectangular caps in original primary cameras.
Tall repeated features use their own measured height and a co-planar rectangular top,
never the small low-hood prior. Nothing in this module reads review imagery.
"""
from chips4 import *
from physical4 import Surface
from rays4 import Roof,unit,left,length
from lowreview4 import relative
from low4 import grant,supported
from scipy.ndimage import label
import math, itertools
def aperture_check(t,m,d):
    path=d/t['file'];need(digest(path)==t['sha'],'aperture data changed')
    with np.load(path)as f:rgb=f['pix'][:,0];valid=f['valid'][:,0]
    x,y=np.meshgrid(*(np.arange(-dx,dx+1)*t['step'] for dx in t['half']))
    X=np.c_[x.ravel(),y.ravel()]
    contrast=[]
    for s in m['edge_views']:
        a=np.radians(s['angle']);U=np.r_[np.cos(a),np.sin(a)];V=left(U)
        xy=(X-s['xy'])@np.stack([U,V],1)
        L=np.abs(xy/s['size']);j=s['j']
        mask=valid[j].ravel();pixels=rgb[j].reshape(-1,3).astype('f')
        center=(L.max(1)<.35)&mask
        around=(L.max(1)>.61)&(L.max(1)<.79)&mask
        if center.sum()<20 or around.sum()<30:continue
        a1=np.median(pixels[center],0);b1=np.median(pixels[around],0)
        tone=float(length(a1-b1)/np.sqrt(3))
        sides=[]
        for k in [0,1]:
            for w in [-1,1]:
                band=(xy[:,k]*w>s['size'][k]*.57)&(xy[:,k]*w<s['size'][k]*.82)&(L[:,1-k]<.38)&mask
                if band.sum()>10:sides.append(float(length(a1-np.median(pixels[band],0))/np.sqrt(3)))
        contrast.append(dict(j=j,tone=tone,sides=sides,luminance=float(a1.mean()),spread=float(np.mean(np.abs(pixels[center]-a1)))))
    return contrast
def small_targets(q,m,r):
    hints=[]
    for method in ('roof','discover'):
        f=q/(method+'.json');need(m['inputs'][f.name]==digest(f),'changed label')
        for index,o in enumerate(load(f)['objects']):
            if o['kind']!='vent' or len(o['box'])!=4 or o['confidence']<65:continue
            if max(o.get('count',0),o.get('cols',0),o.get('rows',0))>1:continue
            lo,hi=r.denorm(o['box']).reshape(2,2)
            if min(hi-lo)<.135 or max(hi-lo)>1.15 or max(hi-lo)>2.55*min(hi-lo):continue
            center=(lo+hi)*.5
            old=next((h for h in hints if length(h['xy']-center)<.29),None)
            if old is not None:old['hints'].append([method,index,int(o['confidence'])]);continue
            hints.append(dict(xy=center,spans=hi-lo,hints=[[method,index,int(o['confidence'])]]))
    return hints
def elevated(r,h):
    x,y=r.pixels(h['xy']);pad=int(1.34/r.s)
    u,v=max(0,x-pad),max(0,y-pad);sl=np.s_[v:y+pad,u:x+pad]
    z=r.dz[sl];yy,xx=np.indices(z.shape)
    xy=(np.stack([xx,yy],axis=2)+np.array([u,v]))*r.s
    dist=length(xy-h['xy'])
    use=np.isfinite(z)&(r.d['counts'][sl]>=2)
    near=use&(dist<.51);ring=use&(dist>.74)&(dist<1.24)
    if np.count_nonzero(near)<22 or np.count_nonzero(ring)<55:return None
    valley=np.median(z[ring]);top=np.percentile(z[near],91)
    if top-valley<.325 or top-valley>2.15:return None
    roi=use&(dist<1.05)&(z-valley>max(.20,.59*(top-valley)))
    regions,n=label(roi)
    best=None
    for idx in range(1,n+1):
        live=regions==idx
        pts=xy[live];area=len(pts)*r.s**2
        if area<.035 or area>1.22:continue
        a,b=pts.min(0),pts.max(0)
        if max(b-a)>1.49 or min(b-a)<.12 or area/((b-a+r.s).prod())<.33:continue
        c=np.mean(pts,axis=0);off=length(c-h['xy'])
        if off>.58:continue
        heights=z[live];quant=np.percentile(heights,[20,75,94])
        cost=off+.1*abs(math.log(max(.01,area)/.22))
        item=dict(center=c,extent=b-a+r.s,median=np.median(heights)-valley,
           top=quant[1]-valley,offset=off,ground_bias=valley,area=area,spread=quant[2]-quant[0],
           reference=np.median(r.Z[sl][live]),z=np.percentile(r.d['depth'][sl][live],77))
        if best is None or cost<best[0]:best=cost,item
    return best[1] if best else None
def squareness(r,candidate,cameras,frames):
    # Independently detect each raised top in rectified images. Require a physical patch at the measured altitude.
    p=candidate['center'];top=float(candidate['z']);half=34;s=.024
    Y,X=np.mgrid[-half:half+1,-half:half+1];L=np.stack([X,Y],-1)*s;xy=r.world(p+L)
    maxscore=-1;result=None
    for dz in [0.,-.14,.14,.28]:
        xyz=np.dstack([xy,np.full(xy.shape[:2],top+dz)])
        found=[];panels=[]
        for j,C in enumerate(cameras):
            img,valid=extract(C,xyz);panels.append(img)
            if valid.mean()<.63:continue
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            bg=gray[valid&(np.max(abs(L),axis=2)>.57)]
            if bg.size<60:continue
            bmax=np.median(bg);cut=bmax+max(22.,(np.percentile(gray[valid],97)-bmax)*.45)
            thresh=(gray>cut)&valid
            if cut<73 or thresh.sum()<54:continue
            mask=cv2.morphologyEx(thresh.astype('u1'),cv2.MORPH_OPEN,np.ones((3,3),'u1'))
            options=[]
            for cont in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                area=cv2.contourArea(cont)*s*s
                if not .053<area<.77:continue
                (x,y),(w,h),a=cv2.minAreaRect(cont)
                center=(np.r_[x,y]-half)*s;w=(w+1)*s;h=(h+1)*s
                fill=area/(w*h)
                if length(center)>.37 or min(w,h)<.218 or max(w,h)>.93 or max(w,h)/min(w,h)>1.60 or fill<.60:continue
                if a>45:a-=90;w,h=h,w
                options.append((length(center)+.1*abs(1-fill),dict(j=j,center=center,dims=[w,h],angle=a,fill=fill)))
            if options:found.append(min(options,key=lambda z:z[0])[1])
        if len(found)<3:continue
        def agrees(x,y):return length(x['center']-y['center'])<.154 and np.max(abs(np.log(np.array(x['dims'])/y['dims'])))<.36 and abs(x['angle']-y['angle'])<22.
        group=max(([v for v in found if agrees(u,v)]for u in found),key=len)
        ids=[x['j']for x in group]
        if not supported(frames,ids,3,.35):continue
        delta=np.median([u['center']for u in group],0)
        error=np.median([length(g['center']-delta)for g in group])
        score=len(group)-6*error-.65*abs(dz)
        if score<=maxscore:continue
        maxscore=score
        loc=r.world(p+delta)
        result=dict(grant(frames,ids),role='high_cap',center=loc,xy=[0,0],altitude=top+dz,step=s,
            dims=np.median([x['dims']for x in group],0),angle=np.median([x['angle']for x in group]),
            profile=candidate,align_error=error,fit_shift=dz,individual=group)
        bestpix=panels
    return (result,bestpix)if result is not None else (None,None)
def screen(parent):
    out,seal=read_release(parent);root=D/'extra'/parent
    original=load(root/'detections.json');idx=load(root/'index.json')
    need(original['source']==digest(root/'index.json')and idx['source']==digest(out/'locked.json'),'captured inputs changed')
    allrows={};acc=Counter()
    for pos,k in enumerate(seal['keys']):
        folder=root/k;q=DATA/k
        need(digest(folder/'observations.json')==idx['rows'][k],'mismatch')
        rec=load(folder/'observations.json');location={};roof=[]
        for row in original['rows'][k]:
            if row['accepted']and row['accepted'][0]['role']=='ridge':continue
            if row['accepted']:roof.append(row)
        hints=[]
        for f in ('roof.json','discover.json'):
            hints.extend(a for a in load(q/f)['objects']if a['kind']=='vent'and a['confidence']>=65)
        if not roof and not hints:continue
        m,geo,obs=read_assembly(out,seal,k);r=Roof(q)
        need(digest(q/'surface.npz')==load(q/'input_lock.json')['files']['surface.npz'],'depth changed')
        for row in roof:
            t=rec['items'][row['seq']];details=[]
            for det in row['accepted']:
                U=np.array(t['U']);c=t['center']+U*det['xy'][0]+left(U)*det['xy'][1]
                rel=relative(r,c,(det['diameter']*.44 if det['role']=='hood' else min(det['dimensions'])*.39))
                tone=aperture_check(t,det,folder)if det['role']=='light'else []
                details.append(dict(relief=rel,contrast=tone))
                if tone:print('FRAME',k,'color difference',np.round([a['tone']for a in tone],1), 'intensity',np.round([a['luminance']for a in tone],1),flush=True)
            location[str(row['seq'])]=details
        proposals=small_targets(q,m,r)
        take=[]
        for h in proposals:
            peak=elevated(r,h)
            if peak:take.append((h,peak))
        candidates=[]
        if take:
            supply=list(choose(q,k,m,n=7));cams=[c for _,c in supply];frames=[dict(i=o['i'],sha=o['sha'],dir=o['dir'])for o,c in supply]
            for j,(hint,peak)in enumerate(take):
                result,panels=squareness(r,peak,cams,frames)
                candidate=dict(hint=hint,peak=peak,measurement=result)
                if result:
                    path=folder/('raised%03d.npz'%j);np.savez_compressed(path,pix=np.asarray(panels)[:,None])
                    candidate.update(file=path.name,sha=digest(path),frames=frames,U=r.R[:,0],step=result['step'])
                candidates.append(candidate)
            acc['proposed']+=len(take);n=sum(v['measurement'] is not None for v in candidates)
            acc['matched']+=n
            print('CAPS',k,len(proposals),len(take),n,flush=True)
        allrows[k]=dict(checks=location,proposed=proposals,raised=candidates,source=digest(q/'surface.npz'))
    write(root/'heights.json',dict(original=digest(root/'detections.json'),rows=allrows,stats=acc))
    print('CAPS TOTAL',acc,flush=True)
if __name__=='__main__':screen(sys.argv[1])
