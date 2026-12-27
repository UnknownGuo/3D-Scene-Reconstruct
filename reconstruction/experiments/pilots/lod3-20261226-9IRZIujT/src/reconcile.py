"""Resolve a disputed classification only when the proposed flush skylight is
inconsistent with a transverse raised bright body and a dark downslope rack.
Record both competing readings. No extra data access or building overrides."""
import numpy as np
def reconcile(target,secondary,primary):
    result=[]
    step=target.step
    for candidate in secondary:
        if candidate['kind']!='skylight' or len(candidate.get('views',[]))<2:continue
        x,y,b,r=np.rint(np.array(candidate['box'])*[target.w,target.h,target.w,target.h]/1000).astype(int)
        if not (0<=x<b<=target.w and 0<=y<r<=target.h):continue
        u,v=(x+b)*.5,(y+r)*.5
        others=[p for p in primary if p['kind'] in ('vent','tank','hvac','other') and p['confidence']<70 and len(p['box'])==4 and
                p['box'][0]<=1000*u/target.w<=p['box'][2] and p['box'][1]<=1000*v/target.h<=p['box'][3]]
        if not others:continue
        transposed=(r-y)>(b-x)
        img=target.im;host=target.Z;recon=target.d['depth'];counts=target.d['counts']
        if transposed:
            img,host,recon,counts=(a.swapaxes(0,1) for a in (img,host,recon,counts))
            x,y,b,r=y,x,r,b
        w=b-x;h=r-y
        if not (1.<w*step<3.2 and .2<h*step<1.15 and w/h>=1.55):continue
        region=np.s_[y:r,x:b]
        above=recon[region]-host[region]
        strong=(counts[region]>=3)&(above>.55)&(above<2.4)
        if strong.mean()<.32:continue
        # Require a bright transverse strip with a large majority of the span
        # covered, plus a drop in height and brightness along the roof pitch.
        intensity=img.mean(axis=2)
        stripe=np.percentile(intensity[region],25,axis=1).max()
        if stripe<155:continue
        for sign in (1,-1):
            def section(a,c):
                lo,hi=sorted((int((y+r)/2+sign*w*a),int((y+r)/2+sign*w*c)))
                return np.s_[max(0,lo):max(0,hi),x+w//6:b-w//6]
            lower=section(.35,.76)
            if host[lower].size<.13*w*w or np.isfinite(host[lower]).mean()<.9:continue
            drop=np.nanmedian(host[region])-np.nanmedian(host[lower])
            contrast=stripe-np.median(intensity[lower])
            if drop<.18 or contrast<38:continue
            ext=round(1.02*w)
            box=[x,y,b,y+ext] if sign==1 else [x,r-ext,b,r]
            if transposed:box=[box[1],box[0],box[3],box[2]]
            edge=(('left','right') if transposed else ('top','bottom'))[int(sign<0)]
            norm=np.rint(1000*np.asarray(box)/[target.w,target.h,target.w,target.h]).clip(0,1000).astype(int)
            result.append(dict(kind='solar_thermal',box=norm,edge=edge,cols=0,rows=0,confidence=65,
                evidence='raised transverse body above dark sloping rack',confidence_basis='rule score only',
                readings=[others[0],candidate],views=candidate['views'],geometry=dict(
                slope_drop=drop,contrast=contrast,elevated_fraction=strong.mean(),span=w*step)))
            break
    return result
