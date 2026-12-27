"""Metric modeling-only detection, global fits and fail-closed assembly of industrial runs."""
import os, sys, json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from scipy import ndimage as ndi
import observations as ob
from rtmodel import readmesh
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'buildings'))
from crop_roofs import ModelingImages, project
cv2.setNumThreads(1)

def raster(site, cell=.14):
    rt=ROOT/'integrated'/site/'rt'
    box=np.array(ob.load(rt/'manifest.json')['bbox_m'])
    origin=box[0,:2]
    w,h=np.ceil((box[1,:2]-origin)/cell).astype(int)
    high=np.full((h,w),-np.inf,'f4'); low=-high
    count=np.zeros((h,w),'i4'); n=0
    for b in ob.Survey(site).surfaces():
        n+=len(b.xyz)
        i,j=np.floor((b.xyz[:,:2]-origin)/cell).astype('i4').T
        good=(i>=0)&(j>=0)&(i<w)&(j<h)
        idx=(j[good],i[good]); z=b.xyz[good,2]
        np.maximum.at(high,idx,z);np.minimum.at(low,idx,z);np.add.at(count,idx,1)
    return dict(site=site,role='modeling',origin=origin,cell=cell,high=high,low=low,
                count=count,n=n,source=ob.clouds(site)[1],bbox=box,rt=rt)


def norm(v):return np.linalg.norm(v,axis=-1)
def unit(v):return np.asarray(v)/np.expand_dims(norm(v),-1)
def perp(v):return np.array([-v[1],v[0]])

def background(a):
    origin,step,h=a['origin'],a['cell'],a['high']
    rt=a['rt']; manifest=ob.load(rt/'manifest.json')
    solid=np.zeros(h.shape,'u1')
    for obj in manifest['objects']:
        if obj['kind'] not in ('building','bridge','other'):continue
        v,f=readmesh(rt/obj['mesh']); pix=np.floor((v[:,:2]-origin)/step).astype('i4')
        for face in pix[f]:cv2.fillConvexPoly(solid,face,1)
    v,f=readmesh(rt/'topology/Terrain.ply')
    xy=np.floor((v[:,:2]-origin)*2).astype('i4')
    n,m=np.ceil(np.array(h.shape)*2*step).astype('i4')+1
    z=np.full((n,m),-np.inf,'f4');x,y=xy.T
    use=(x>=0)&(y>=0)&(x<m)&(y<n)
    np.maximum.at(z,(y[use],x[use]),v[use,2]); z=ndi.maximum_filter(z,3)
    if not np.isfinite(z).all():z=z[tuple(ndi.distance_transform_edt(~np.isfinite(z),return_indices=True,return_distances=False))]
    return cv2.dilate(solid,np.ones((3,3),'u1')),z

def seed_stat(a,sel,line,off,ground):
    xy=(line.reshape(2,2)+off+.5)*a['cell']+a['origin']; step=a['cell']
    d=unit(xy[1]-xy[0]);p=xy.mean(0); l=norm(xy[1]-xy[0]);b=perp(d)
    t,w=np.mgrid[-l*.5:l*.5:step,-2.66:2.67:step]
    ij=np.floor((p-a['origin']+t[:,:,None]*d+w[:,:,None]*b)/step).astype(int)
    xi,yi=ij.transpose(2,0,1);valid=(xi>=0)&(xi<sel.shape[1])&(yi>=0)&(yi<sel.shape[0])
    s=valid.copy();s[valid]=sel[yi[valid],xi[valid]]
    count=s.sum(1); ridges=count>0
    if ridges.mean()<.54:return 'sparse_axis'
    h=a['high'][yi[s],xi[s]];scatter=np.subtract(*np.percentile(h,[85,15]));z0=np.median(h)
    if scatter>.25:return 'variable_elevation'
    shift=np.median((s*w).sum(1)[ridges]/count[ridges]); p=p+shift*b
    width=np.subtract(*np.percentile(w[s],[96,4]))+step
    if width<.40 or width>4.4:return 'width_range'
    if np.mean(np.abs(w[s]-shift)>width*.7)>.10:return 'crossing'
    agl=z0-np.median(ground[(yi[s]*step*2).astype(int),(xi[s]*step*2).astype(int)])
    return dict(p=p,d=d,span=l,width=width,top=z0,coverage=ridges.mean(),scatter=scatter,agl=agl)

def roof_ridges(z,solid):
    # Propose elevated roof service routes too. A candidate may still be a parapet.
    mask=np.zeros_like(solid)
    for start in range(0,len(z),700):
        lo=max(0,start-24);hi=min(len(z),start+724);h=z[lo:hi]
        if not solid[lo:hi].any():continue
        b=ndi.median_filter(np.maximum(h,-1000),3)
        ok=(solid[lo:hi]>0)&(np.abs(h-b)<.18)
        k,j=np.where(ok);g=np.zeros(len(j),bool)
        for d in (7,10,15):
            e=round(.7071*d)
            for i,l in ((0,d),(d,0),(e,e),(-e,e)):
                left=b[(k+i).clip(0,len(b)-1),(j+l).clip(0,b.shape[1]-1)]
                right=b[(k-i).clip(0,len(b)-1),(j-l).clip(0,b.shape[1]-1)]
                g|=h[k,j]-np.maximum(left,right)>.50
        g&=(k+lo>=start)&(k+lo<start+700)
        mask[k[g]+lo,j[g]]=1
    return mask

def tracks(a):
    solid,ground=background(a);h=a['high'];step=a['cell']; reject=Counter();seeds=[]
    # Bucket only non-building high returns; never interpret missing cells as a surface.
    y,x=np.where((solid==0)&np.isfinite(h));g=ground[(y*step*2).astype(int),(x*step*2).astype(int)]
    m=(h[y,x]-g>=3.3); x,y=x[m],y[m];zz=h[y,x]
    sel=np.zeros(h.shape,'u1');cv2.setRNGSeed(0)
    for delta in (0.,.5):
        bins=np.floor(zz+delta).astype('i4')
        for j in np.unique(bins):
            b=bins==j
            if b.sum()<75:continue
            i,k=x[b],y[b];sel[k,i]=1
            off=np.array([i.min(),k.min()]);sub=sel[off[1]:k.max()+1,off[0]:i.max()+1]
            lines=cv2.HoughLinesP(sub.copy(),1,np.pi/720,threshold=58,minLineLength=round(15/step),maxLineGap=round(2.8/step))
            if lines is not None:
                for line in lines.reshape(-1,4):
                    r=seed_stat(a,sel,line,off,ground)
                    if isinstance(r,str):reject[r]+=1
                    else:seeds.append(r)
            sel[k,i]=0
    ridges=roof_ridges(h,solid)
    yy,xx=np.where(ridges);gg=ground[(yy*step*2).astype(int),(xx*step*2).astype(int)]
    ridges[yy[h[yy,xx]-gg<3.3],xx[h[yy,xx]-gg<3.3]]=0
    lines=cv2.HoughLinesP(ridges.copy(),1,np.pi/720,threshold=58,minLineLength=round(12/step),maxLineGap=9)
    if lines is not None:
        for line in lines.reshape(-1,4):
            xy=line.reshape(2,2)
            x0,y0=np.rint(np.linspace(*xy,100)).astype(int).T
            vals=h[y0,x0][ridges[y0,x0]>0]
            if len(vals)<20:reject['weak_profile']+=1;continue
            peak=np.median(vals)
            sl=tuple(slice(max(0,i-23),j+24) for i,j in zip(xy.min(0)[::-1],xy.max(0)[::-1]))
            sel[sl]=(ridges[sl]>0)&(abs(h[sl]-peak)<.23)
            r=seed_stat(a,sel,line,np.zeros(2),ground);sel[sl]=0
            if isinstance(r,str):reject[r]+=1
            else:seeds.append(r)
    result=[]
    for r in sorted(seeds,key=lambda x:x['span']*x['coverage'],reverse=True):
        for prev in result:
            dist=r['p']-prev['p'];d=prev['d']
            if (abs(d@r['d'])>.992 and abs(dist@perp(d))<max(.55,.56*prev['width']) and
                abs(dist@d)<.50*prev['span'] and abs(r['top']-prev['top'])<.55):
                reject['repeat_seed']+=1;break
        else:result.append(r)
    return dict(tracks=result,seeds=sum(reject.values())+len(result),rejects=dict(reject),clear_cells=len(x))


def samples(a,p,d,s,q,key='high'):
    ij=np.floor((p-a['origin']+np.asarray(s)[...,None]*d+np.asarray(q)[...,None]*perp(d))/a['cell']).astype(int)
    h=a[key];i,j=ij[...,0],ij[...,1]
    return h[j.clip(0,len(h)-1),i.clip(0,h.shape[1]-1)]

def pairs(a):
    h,l,c=a['high'],a['low'],a['cell']
    # Vertical side seeds, including the inner side of roof valleys.
    side=((h-l>.43)&(h-l<2.3)&(a['count']>=4)).astype('u1')
    cv2.setRNGSeed(0)
    y,x=np.where(side>0);lines=[];side.fill(0)
    for shift in (0.,.5):
        bins=np.floor(h[y,x]+shift).astype(int)
        for val in np.unique(bins):
            b=bins==val
            if b.sum()<50:continue
            i,j=x[b],y[b];side[j,i]=1
            offset=np.array([i.min(),j.min()]);sub=side[offset[1]:j.max()+1,offset[0]:i.max()+1]
            cc=cv2.HoughLinesP(sub.copy(),1,np.pi/1080,threshold=32,minLineLength=round(8.6/c),maxLineGap=round(1.25/c))
            if cc is not None:lines.extend(cc.reshape(-1,2,2)+offset)
            side[j,i]=0
    if not lines:return []
    edges=(np.array(lines)+.5)*c+a['origin'];ds=unit(edges[:,1]-edges[:,0]);mid=edges.mean(1);lens=norm(edges[:,1]-edges[:,0]);pairs=[]
    # Hough can fragment one of the two sides. Vote for an opposed parallel
    # edge on the ORIGINAL vertical returns, not a second copy of a weak line.
    mates=[]
    for p,d,span in zip(mid,ds,lens):
        s=np.arange(-span*.5,span*.5,c)[:,None];q=np.arange(-2.6,2.61,c*.5)
        top=samples(a,p,d,s,q);bottom=samples(a,p,d,s,q,'low')
        hits=(top-bottom>.43)&(top-bottom<2.3)
        for sign in [-1,1]:
            votes=ndi.maximum_filter1d(hits,3,axis=1).mean(0);votes[q*sign<.52]=0
            k=np.argmax(votes+.25*hits.mean(0)*(q*sign>.52))
            if votes[k]>=.65:mates.append(p+perp(d)*q[k]+np.array([-.5,.5])[:,None]*span*d)
    if mates:
        edges=np.concatenate([edges,mates]);ds=unit(edges[:,1]-edges[:,0]);mid=edges.mean(1);lens=norm(edges[:,1]-edges[:,0])
    for i,(p,d) in enumerate(zip(mid,ds)):
        b=perp(d);w=(mid-p)@b
        ok=(abs(ds@d)>.998)&(abs(w)>.46)&(abs(w)<2.7)&(abs((mid-p)@d)<.55*(lens[i]+lens))
        for j in np.flatnonzero(ok&(np.arange(len(ds))>i)):
            axis=unit(d+ds[j]*np.sign(ds[j]@d));t=(mid[j]-p)@axis
            lo=max(-lens[i]/2,t-lens[j]/2);hi=min(lens[i]/2,t+lens[j]/2)
            if hi-lo<7.6:continue
            width=abs((mid[j]-p)@perp(axis));span=max(lens[i],lens[j]);center=(mid[j]+p)/2
            if span<=9. or width<=.4:continue
            x=np.arange(-span/2,span/2,c)[:,None];q=np.arange(-1.,1.01,.12)[None,:]*width*.39
            z=samples(a,center,axis,x,q);cover=np.isfinite(z).mean(1)>.67
            if cover.mean()<.78:continue
            top=np.median(z[cover]);good=(abs(z-top)<.145).mean(1)>=.7
            if good.mean()<=.75:continue
            spread=np.subtract(*np.percentile(z[cover],[90,10]))
            if not np.isfinite(spread) or spread>=.19:continue
            heights=[]
            for sign in (-1,1):
                q=sign*width*.5+np.arange(-.19,.21,.065)[None,:]
                hi1=samples(a,center,axis,x,q);lo1=samples(a,center,axis,x,q,'low')
                heights.append(np.percentile((hi1-lo1).max(1),55))
            if min(heights)<=.43:continue
            pairs.append(dict(p=center,d=axis,span=span,width=width,top=top,coverage=good.mean(),spread=spread,rise=min(heights)))
    out=[]
    for t in sorted(pairs,key=lambda r:-r['span']*r['coverage']):
        if any(abs(t['d']@s['d'])>.99 and abs((t['p']-s['p'])@perp(s['d']))<.4 and abs((t['p']-s['p'])@s['d'])<.5*s['span'] for s in out):continue
        out.append(t)
    return out

def survey(site,tracks):
    if not tracks:return []
    buckets=[];pts=[[] for _ in tracks];ids=[[] for _ in tracks]
    for t in tracks:
        p,d=t['p'],t['d'];w=max(2.3,t['width']*.7+.8);s=t['span']/2+3.
        delta=s*abs(d)+w*abs(perp(d));lo,hi=np.floor(np.array([p-delta,p+delta])/6.).astype('i8')
        j,k=np.mgrid[lo[0]:hi[0]+1,lo[1]:hi[1]+1];buckets.append((j*100000+k).ravel())
    all_blocks=np.unique(np.concatenate(buckets))
    for batch in ob.Survey(site).surfaces():
        x=batch.xyz; i,j=np.floor(x[:,:2]/6.).astype('i8').T;key=i*100000+j
        raw=np.flatnonzero(np.isin(key,all_blocks));order=raw[np.argsort(key[raw],kind='stable')];sorted_key=key[order]
        for n,(t,keys) in enumerate(zip(tracks,buckets)):
            a,b=np.searchsorted(sorted_key,keys),np.searchsorted(sorted_key,keys,side='right')
            if not (b>a).any():continue
            ix=np.concatenate([order[m:k] for m,k in zip(a,b) if k>m]);local=x[ix,:2]-t['p']
            ok=(abs(local@t['d'])<t['span']/2+3)&(abs(local@perp(t['d']))<max(2.3,t['width']*.7+.8))&(abs(x[ix,2]-t['top'])<3.)
            ix=np.sort(ix[ok]);pts[n].append(x[ix]);ids[n].append(batch.source_index[ix])
    return [(np.concatenate(v),np.concatenate(i)) if v else (np.empty((0,3)),np.empty(0,'i8')) for v,i in zip(pts,ids)]



def linefit(x,y):
    # IRLS on equally weighted station medians; one global linear trend only.
    A=np.c_[x,np.ones(len(x))];wt=np.ones(len(x))
    for _ in range(5):
        beta=np.linalg.lstsq(A*wt[:,None],y*wt,rcond=None)[0]
        wt=1/np.sqrt(1+((A@beta-y)/.05)**2)
    return beta

def pct(v,r=90):return float(np.percentile(v,r))

def fit(t,x):
    result=dict(reject=[],n=len(x));reason=result['reject']
    p,d,span,w,z=t['p'],t['d'],t['span'],t['width'],t['top']
    rel=x[:,:2]-p;s=rel@d;u=rel@perp(d);h=x[:,2]-z
    lid=(abs(u)<.43*w)&(abs(h)<.16)
    observed=np.sort(s[lid&(abs(s)<span*.5)])
    result.update(lid_points=len(observed))
    if len(observed)<100:reason.append('weak_lid');return result
    gaps=np.diff(np.r_[-span*.5,observed,span*.5]); counts=np.histogram(observed,np.arange(-span*.5,span*.5+.05,.05))[0]
    freq=np.fft.rfftfreq(len(counts),.05);spec=np.abs(np.fft.rfft(counts-counts.mean()));cand=(freq>.20)&(freq<3.0)
    peak=np.argmax(spec*cand)
    result.update(max_seed_gap=float(max(gaps)),seed_gaps_over_055=int((gaps>.55).sum()),lid_period_m=1/freq[peak] if peak else None,
                  lid_period_ratio=float(spec[peak]/max(1,counts.sum())))
    if (gaps>.55).sum()>=3 or (result['lid_period_ratio']>.30 and max(gaps)>.55):
        reason.append('interrupted_or_periodic_not_solid');return result
    # Independent two-wall samples by station; only robustly supported sides steer the axis.
    bands=(abs(abs(u)-w/2)<min(.22,.24*w))&(h<-.16)&(h>-min(2.,w*1.03))
    station=[];step=.65
    for k in np.arange(-span/2,span/2,step):
        sel=(s>=k)&(s<k+step);L=sel&bands&(u<0);R=sel&bands&(u>0);T=sel&lid
        if min(L.sum(),R.sum())<4 or T.sum()<12:continue
        station.append([k+step/2,np.median(u[L]),np.median(u[R]),np.median(h[T]),pct(-h[L],93),pct(-h[R],93)])
    result.update(stations=len(station),profiles=station)
    if len(station)<max(10,.40*span/step):reason.append('insufficient_opposed_walls');return result
    ss,wl,wr,ht,dl,dr=np.array(station).T
    a,b=linefit(ss,(wr+wl)/2);gz,intercept=linefit(ss,ht)
    axis=unit(d+a*perp(d)); ph=p+b*perp(d);s=(x[:,:2]-ph)@axis;u=(x[:,:2]-ph)@perp(axis)
    slope=gz/np.hypot(1,a);top=z+intercept;dw=np.median(wr-wl)/np.hypot(1,a);dh=np.median(np.r_[dl+ht,dr+ht])
    err=x[:,2]-(top+s*slope);side=(abs(abs(u)-dw/2)<.18)&(err<-.16)&(err>-dh-.02)&(abs(s)<span*.45)
    lid=(abs(u)<dw*.41)&(abs(err)<.15)
    bins=np.arange(-span/2-2.5,span/2+2.5,.15);counts=np.histogram(s[lid],bins)[0]
    # Only extend the contiguous measured top. Never fill a 0.55 m cloud void.
    supported=counts>=3
    lab,_=ndi.label(ndi.binary_closing(supported,iterations=1));cid=lab[len(lab)//2]
    if not cid or not side.any():reason.append('no_connected_evidence');return result
    valid=np.flatnonzero(lab==cid);s0,s1=bins[valid[0]],bins[valid[-1]+1]
    inlier=lid&(s>=s0)&(s<=s1);st=np.sort(s[inlier]);gap=float(np.max(np.diff(np.r_[s0,st,s1])))
    p0=ph+s0*axis;p1=ph+s1*axis
    start=np.r_[p0,top+s0*slope-dh/2];end=np.r_[p1,top+s1*slope-dh/2]
    result.update(start=start,end=end,axis=unit(end-start),length=norm(end-start),width=dw,height=dh/np.hypot(1,slope),
                  top_p90=pct(abs(err[inlier])),top_inliers=int(inlier.sum()),wall_p90=pct(abs(abs(u[side])-dw/2)),
                  wall_inliers=int(side.sum()),gap=gap,center_p90=pct(abs((wr+wl)/2-a*ss-b)),width_p90=pct(abs(wr-wl-dw)),
                  height_p90=pct(abs(np.r_[dl+ht,dr+ht]-dh)),side_support=np.array([(side&(u<0)).sum(),(side&(u>0)).sum()]))
    for condition,tag in [(gap>.55 or result['length']<max(11.,.80*span),'short_or_gap'),
            (abs(slope)>.04 or result['center_p90']>.12,'center_drift'),(result['width_p90']>.16 or result['height_p90']>.22,'variable_section'),
            (result['top_p90']>.09 or result['wall_p90']>.13 or min(result['side_support'])<90,'weak_plane'),
            (not (.50<dw<2.8 and .45<dh<2. and .4<dh/dw<1.6),'not_duct_section')]:
        if condition:reason.append(tag)
    return result



def basis(f):
    d=np.asarray(f['axis']);n=np.r_[perp(unit(d[:2])),0.]
    return np.array([d,n,np.cross(d,n)])

def proj(c,pts):
    if c['role']!='modeling':raise ValueError('non-modeling image')
    cam=(pts-c['C'])@c['R'].T;uv=cam@c['K'].T
    return uv[...,:2]/uv[...,2,None],cam[...,2]

def seams(signal,s):
    from scipy.signal import find_peaks
    from itertools import combinations
    # Coherent transverse ridges in a metric strip, not a preset pitch or seam origin.
    hp=ndi.gaussian_filter1d(signal,5,axis=1)-ndi.gaussian_filter1d(signal,.85,axis=1)
    votes=ndi.maximum_filter1d(hp,5,axis=1)>5
    score=np.median(hp,axis=0);peaks=find_peaks(score,distance=9,prominence=6)[0]
    peaks=[i for i in peaks if .55<s[i]<s[-1]-.55 and score[i]>5.5 and votes[:,i].sum()>=3]
    data=[dict(s=s[k],views=int(votes[:,k].sum()),dn=score[k]) for k in peaks]
    best=None
    for x,y,z in combinations(peaks,3):
        pitch=.5*(s[z]-s[x]);err=abs(s[y]-s[x]-pitch)
        if not 1.3<=pitch<=6. or err>.12 or pitch<.18*s[-1]:continue
        evidence=min(score[x],score[y],score[z])+.45*sum(score[[x,y,z]])-err*15
        if best is None or evidence>best[0]:best=evidence,[x,y,z],pitch,err
    if not best:return dict(seam_candidates=data,joints=[])
    _,indices,pitch,err=best
    for i in peaks:
        if i not in indices and abs(abs((s[i]-s[indices[0]])/pitch)-round(abs((s[i]-s[indices[0]])/pitch)))*pitch<.12 and min(abs(s[i]-s[k]) for k in indices)>.7*pitch:
            indices.append(i)
    return dict(seam_candidates=data,joints=s[sorted(indices)].tolist(),pitch=pitch,pitch_err=err)

def photo(f,cams,images):
    if any(c['role']!='modeling' for c in cams):raise ValueError('non-modeling camera')
    d,n,up=basis(f);w,h,L=f['width'],f['height'],f['length'];origin=f['start']+h*.5*up
    mid=origin+d*(L*.5);s=np.arange(.04,L-.04,.02);b=np.arange(-w/2-.35,w/2+.36,.02)
    xyz=origin+s[:,None,None]*d+b[None,:,None]*n
    a={k:np.array([c[k] for c in cams]) for k in ('R','C','K','shape')}
    corners=xyz[[0,0,-1,-1],[0,-1,-1,0]];uv,dep=project(a,corners[None,:,:]);toward=a['C']-mid;unit_cam=unit(toward)
    safe=(dep.min(1)>1)&np.all((uv>5)&(uv<a['shape'][:,None,::-1]-5),axis=(1,2))&(unit_cam@up>.52)
    scale=norm(toward)/a['K'][:,0,0];order=np.argsort(scale,kind='stable');records=[];profiles=[];valid=[];dirs=[];errs=[];colors=[]
    for i in order[safe[order]][:10]:
        c=cams[i];p,img,digest=images.get(c);depth=ob.depth(c);U,Z=proj(c,xyz);xx,yy=np.floor(U).astype(int).transpose(2,0,1)
        delta=depth[yy,xx]-Z;rr=img[yy,xx].astype('f4');inside=abs(b)<.34*w
        lid=delta[:,inside];ok=abs(lid)<.15;rgb=rr[:,inside];gray=np.median(rgb,axis=(1,2));match=ok.mean(1)>.55
        # Real edge response in local world strip, residual in native undistorted pixels.
        grad=np.abs(rr[:,3:]-rr[:,:-3]).mean(2);u_mid=(b[3:]+b[:-3])*.5
        errors=[];strength=[];ctrl=[]
        for sign in (-1,1):
            q0=sign*w*.5;cand=np.flatnonzero(abs(u_mid-q0)<.19);expected,_=proj(c,origin+s[:,None]*d+q0*n)
            peak=cand[np.argmax(grad[:,cand],axis=1)];amp=grad[np.arange(len(s)),peak]
            hit=(U[np.arange(len(s)),peak]+U[np.arange(len(s)),peak+3])*.5
            errors.append(norm(hit-expected));strength.append(amp)
            ctrl.append(np.median(grad[:,abs(u_mid-(q0-sign*.27))<.045],axis=1))
        strength=np.stack(strength);ctrl=np.stack(ctrl);errors=np.stack(errors);active=(strength>12)&match[None,:]
        rec=dict(name=c['name'],sequence=c['sequence'],role=c['role'],original=str(p),sha256=digest,depth_sha256=c['sha256'],
                 K=c['K'],R=c['R'],C=c['C'],shape=c['shape'],direction=unit_cam[i],metric_gsd=scale[i],
                 top_uv=proj(c,origin+np.array([0.,L])[:,None]*d)[0],lid_samples=lid.size,depth_match=ok.mean(),
                 occluded_fraction=((lid<-.15)&(depth[yy,xx][:,inside]>0)).mean(),depth_invalid=(depth[yy,xx][:,inside]<=0).mean(),
                 behind_fraction=(lid>.15).mean(),depth_p90=pct(abs(lid[ok])) if ok.any() else None,
                 edge_med_px=np.median(errors[active]) if active.any() else None,edge_support=active.mean(1),edge_dn=np.median(strength),
                 interior_dn=np.median(ctrl),rgb=np.median(rgb,axis=(0,1)))
        rec['used']=bool(ok.mean()>.72 and min(rec['edge_support'])>.40 and rec['edge_dn']>rec['interior_dn']*1.8 and rec['edge_med_px']<4.)
        records.append(rec)
        if rec['used']:
            profiles.append(gray);valid.append(match);dirs.append(unit_cam[i]);errs.extend(errors[active]);colors.append(rec['rgb'])
    result=dict(reject=[],used=[r for r in records if r['used']],excluded=[r for r in records if not r['used']],frame_total=len(cams),full_frame=int(safe.sum()))
    if len(profiles)<3:result['reject'].append('too_few_verified_photos');return result
    ok=np.sum(valid,axis=0)>=2;dirs=np.array(dirs);rgb=np.median(colors,axis=0)
    result.update(depth_two=ok.mean(),stations=len(s),angle_deg=np.degrees(np.arccos(np.clip(np.min(dirs@dirs.T),-1.,1.))),
                  edge_med_px=pct(errs,50),edge_p90_px=pct(errs),median_rgb=rgb,**seams(np.array(profiles),s))
    ids=np.where(ok)[0]
    if len(ids):result.update(s0=s[ids[0]],s1=s[ids[-1]],max_photo_gap=np.diff(s[ids]).max(initial=0.))
    if result['depth_two']<=.9 or result.get('max_photo_gap',1.)>.4:result['reject'].append('depth_coverage')
    if result['angle_deg']<=15:result['reject'].append('insufficient_baseline')
    if len(result['joints'])<3:result['reject'].append('no_repeating_joint_evidence')
    if min(rgb)<105 or np.ptp(rgb)>35:result['reject'].append('no_neutral_sheet_signature')
    return result



def end_scan(f,p,sign):
    _,n,_=basis(f);d=unit(f['axis'][:2]);a=f['start'][:2]+d*(f['length']-.50*f['width'])
    return dict(p=a+sign*n[:2]*11.,d=sign*n[:2],width=f['width'],span=22.,top=f['end'][2]+f['height']/2)

def bend(f,p,stub,points,sign):
    # Look beyond a terminal only if a real perpendicular elevated ribbon continues there.
    w=f['width'];h=f['height'];d=unit(f['axis'][:2]);q=stub['d'];z0=stub['top'];u0=f['length']-w*.5
    x=points[:,:2]-f['start'][:2];s=x@q;u=x@d-u0;z=points[:,2]
    rows=[];failed=dict(reject=['no_measured_upturned_extension'],sign=sign)
    for t in np.arange(.90,22.,.25):
        b=(abs(s-t)<.125)&(z>z0-.28)&(z<z0+1.85)&(abs(u)<1.65*w)
        lid=z[b&(abs(u)<.35*w)]
        if len(lid)<18:break
        peak=pct(lid,68);ok=b&(abs(z-peak)<.12)
        if ok.sum()<16:break
        lo,hi=np.percentile(u[ok],[2,98]);width=hi-lo
        if not .63*w<width<1.42*w:break
        rows.append([t,peak,(lo+hi)/2,width,int(ok.sum())])
    failed.update(confirmed_bins=len(rows))
    if len(rows)<40:return failed
    vec=np.array(rows);ts,zt,ct,wt,nt=vec.T;low=np.median(zt[:10]);high=np.median(zt[-12:]);rise=high-low
    if not .45<rise<1.65 or abs(low-z0)>.15:return failed
    arm=ts[-1]+.125;center=u0+np.median(ct);first_z=(f['start'][2]+f['end'][2]+h)/2
    zbase=np.median([first_z,first_z,low,z0]);rise=high-zbase
    # Estimate the 45 degree ramp origin by all observed inclined bins. A sharp
    # discontinuity or a missing ramp cannot license a connector.
    ramp=(zt>zbase+.12)&(zt<high-.12)
    if ramp.sum()<2:return failed
    run_in=np.median(ts[ramp]-(zt[ramp]-zbase));run_out=run_in+rise
    Z=zbase+np.clip(ts-run_in,0.,rise);p90=pct(abs(Z-zt))
    ramp_points=(s>run_in)&(s<run_out)&(abs(u-(center-u0))<w*.40)&(abs(z-(zbase+s-run_in))<.15)
    data=dict(reject=[],sign=sign,turn_s=center,turn_length=arm,zbase=zbase,rise=rise,ramp_start=run_in,ramp_end=run_out,
              run_length=center-p['s0']+arm+(np.sqrt(2)-1)*rise,center_p90=pct(abs(ct-np.median(ct))),
              width_change_p90=pct(abs(wt-w)),top_p90=p90,ramp_cloud=int(ramp_points.sum()),profiles=rows,
              terminal_width=width,first_z_shift=max(abs(f['start'][2]+h/2-zbase),abs(z0-zbase)))
    if (data['center_p90']>=.11 or data['width_change_p90']>=.17 or p90>=.13 or data['ramp_cloud']<60 or
        run_in<2. or run_out>arm-2 or data['first_z_shift']>.085 or arm<14 or data['run_length']<27):
        data['reject'].append('bend_not_constant_or_unresolved')
    return data

def inspect_bend(f,t,cams,imgs):
    w=f['width'];D=np.r_[unit(f['axis'][:2]),0.];B=np.r_[perp(D)*t['sign'],0.];Z=np.array([0.,0.,1.])
    origin=np.r_[f['start'][:2],t['zbase']]+D*t['turn_s'];s=np.arange(.64*w,t['turn_length']-.12,.05)
    b=np.arange(-w*.5-.3,w*.5+.31,.025);top=origin+B*s[:,None]+np.clip(s-t['ramp_start'],0.,t['rise'])[:,None]*Z
    pts=top[:,None,:]+b[None,:,None]*D;mid=np.mean(top,axis=0);ramp=(s>t['ramp_start'])&(s<t['ramp_end'])
    good=[];matches=[];errors=[];dirs=[];tried=0
    for c in sorted(cams,key=lambda c:norm(c['C']-mid)/c['K'][0,0]):
        if unit(c['C']-mid)@Z<.52:continue
        uv,z=proj(c,pts[::5,[0,-1]])
        if z.min()<1 or (uv<10).any() or (uv>=np.array(c['shape'][::-1])-10).any():continue
        tried+=1;path,img,digest=imgs.get(c);dep=ob.depth(c);uv,depth=proj(c,pts)
        if (uv<1).any() or (uv>=np.array(c['shape'][::-1])-1).any():continue
        xx,yy=np.floor(uv).astype(int).transpose(2,0,1);delta=dep[yy,xx]-depth;rr=img[yy,xx].astype('f4')
        ok=abs(delta[:,abs(b)<.32*w])<.18;match=ok.mean(1)>.50
        grad=np.abs(rr[:,2:]-rr[:,:-2]).mean(2);err=[];scores=[]
        for sign in (-1,1):
            ix=np.where(abs(b[1:-1]-sign*w/2)<.18)[0];peak=ix[np.argmax(grad[:,ix],axis=1)]
            strength=grad[np.arange(len(s)),peak];active=match&(strength>12);scores.append(active.mean())
            base_uv,_=proj(c,top+sign*D*w/2);err.extend(norm(uv[np.arange(len(s)),peak+1]-base_uv)[active])
        if ok.mean()>.73 and min(scores)>.40 and pct(err,50)<4.:
            errors.extend(err);matches.append(match);dirs.append(unit(c['C']-mid));good.append(dict(name=c['name'],role=c['role'],sequence=c['sequence'],original=str(path),sha256=digest,
                C=c['C'],R=c['R'],K=c['K'],shape=c['shape'],depth_sha256=c['sha256'],depth_match=ok.mean(),ramp_match=ok[ramp].mean(),edge_support=scores,edge_med_px=pct(err,50)))
        if tried==10:break
    dirs=np.array(dirs);t.update(used=good,full_tested=tried,ramp_verified=sum(int(r['ramp_match']>.62) for r in good))
    if len(good)<3:t['reject'].append('turn_photo_count');return
    t.update(angle_deg=np.degrees(np.arccos(np.clip(np.min(dirs@dirs.T),-1,1))),depth_two=(np.sum(matches,axis=0)>=2).mean(),edge_med_px=pct(errors,50),edge_p90_px=pct(errors))
    if t['angle_deg']<15 or t['depth_two']<=.9 or t['ramp_verified']<2 or t['edge_med_px']>=4:t['reject'].append('turn_reprojection')

def turns(site,rows):
    if not rows:return []
    cams=ob.geometry(site);imgs=ModelingImages();stubs=[end_scan(f,p,sign) for f,p in rows for sign in (-1,1)]
    clouds=survey(site,stubs);out=[]
    for i,(f,p) in enumerate(rows):
        options=[]
        for j,sign in enumerate((-1,1)):
            k=2*i+j;t=bend(f,p,stubs[k],clouds[k][0],sign)
            if not t['reject']:inspect_bend(f,t,cams,imgs)
            options.append(t)
        ok=[t for t in options if not t['reject']]
        if len(ok)!=1:out.append(dict(reject=['ambiguous_or_unconfirmed_turn'],options=options))
        else:out.append({**ok[0],'other':[t for t in options if t['reject']]})
    return out


def round_vote(t,x):
    from scipy.optimize import least_squares
    width=t['width'];p=t['p'];d=t['d'];L=t['span'];r=width/2
    loc=x[:,:2]-p;u=loc@perp(d);s=loc@d;z=x[:,2]-t['top']
    use=(abs(s)<.5*L)&(abs(u)<1.1*r)&(z> -1.35*r)&(z<.16)
    if use.sum()<120:return dict(reject=['insufficient_arc'])
    a=np.linspace(-L/2,L/2,int(np.ceil(L/.40))+1);b=np.linspace(-1.1*r,1.1*r,23)
    lid=np.full((len(a)-1,len(b)-1),-np.inf)
    np.maximum.at(lid,(np.searchsorted(a,s[use])-1,np.searchsorted(b,u[use])-1),z[use])
    i,j=np.where(np.isfinite(lid));y=(b[j]+b[j+1])/2;v=lid[i,j];dist=(a[i]+a[i+1])/2
    if len(v)<75:return dict(reject=['sparse_arc'])
    def residual(beta):
        du,dz,radius,sy,sz=beta
        return np.hypot(y-du-dist*sy,v-dz-dist*sz)-radius
    fit=least_squares(residual,[0.,-r,r,0.,0.],loss='soft_l1',f_scale=.04,
        bounds=([-r*.55,-1.55*r,.55*r,-.03,-.03],[r*.55,-.45*r,1.55*r,.03,.03]),max_nfev=40)
    du,dz,radius,sy,sz=fit.x;err=abs(residual(fit.x));lim=min(.08,.115*radius);hit=err<lim
    angle=np.degrees(np.arctan2(y-du-dist*sy,v-dz-dist*sz));angles=angle[hit]
    span=np.ptp(np.percentile(angles,[3,97])) if len(angles) else 0.
    support=np.bincount(i[hit],minlength=len(a)-1);left=np.bincount(i[hit&(angle< -48)],minlength=len(a)-1);right=np.bincount(i[hit&(angle>48)],minlength=len(a)-1)
    cover=((support>=9)&(left>=1)&(right>=1)).mean();p90=pct(err);reject=[]
    if span<=125 or cover<=.90 or p90>=lim or abs(dz+radius)>.12:reject.append('no_continuous_round_section')
    return dict(reject=reject,radius=radius,arc_deg=span,coverage=cover,radial_p90=p90,sample_cells=len(v),
                axis=unit(np.r_[d+perp(d)*sy,sz]),center=np.r_[p+du*perp(d),t['top']+dz])



def save_json(path,obj):
    if HERE not in path.resolve().parents:raise ValueError('workspace escape')
    path.parent.mkdir(exist_ok=True,parents=True);temp=path.with_suffix('.part')
    temp.write_text(json.dumps(obj,default=ob.default,allow_nan=False,ensure_ascii=False,indent=1)+'\n');temp.replace(path)

def audit_seed(t,cams,images):
    center=np.r_[t['p'],t['top']];d=np.r_[t['d'],0.];n=np.r_[perp(t['d']),0.]
    s=np.arange(-.5*t['span'],.5*t['span'],.10);pts=center+s[:,None,None]*d+np.linspace(-.26,.26,7)[None,:,None]*t['width']*n
    a={k:np.asarray([c[k] for c in cams]) for k in ('R','C','K','shape')};uv,z=project(a,pts[:,3][None,:,:]);avail=np.all((uv>12)&(uv<a['shape'][:,None,::-1]-12),axis=2)&(z>0)
    direction=unit(a['C']-center);order=np.argsort(-avail.mean(1)*direction[:,2]**2/norm(a['C']-center),kind='stable');out=[];dirs=[]
    for j in order:
        if avail[j].sum()<25 or (dirs and np.max(np.array(dirs)@direction[j])>.975):continue
        cam=cams[j];p,img,digest=images.get(cam);uv1,z1=proj(cam,pts);m=np.all((uv1>1)&(uv1<np.array(cam['shape'][::-1])-1),axis=(1,2))&avail[j]
        if m.sum()<25:continue
        xx,yy=np.floor(uv1[m]).astype(int).transpose(2,0,1);z2=ob.depth(cam)[yy,xx];delta=z2-z1[m];valid=z2>0
        intensity=np.median(img[yy,xx],axis=(1,2));out.append(dict(name=cam['name'],role=cam['role'],sequence=cam['sequence'],sha256=digest,depth_sha256=cam['sha256'],
            stations=int(m.sum()),station_total=len(m),valid_frac=valid.mean(),top_match=(abs(delta)<.18).mean(),occluded=((delta<-.18)&valid).mean(),
            behind_050=(delta>.50).mean(),dn_p10_p90=np.percentile(intensity,[10,90]),direction=direction[j]))
        dirs.append(direction[j]);
        if len(out)==3:break
    return out

def scan(site,out):
    if site not in ob.sites or HERE not in out.resolve().parents:raise ValueError('site or path')
    cams=ob.geometry(site)
    if not cams or set(c['role'] for c in cams)!={'modeling'}:raise ValueError('split')
    a=raster(site);print(site,'measured points',a['n'],flush=True)
    tr=tracks(a);proposals=pairs(a);seeds=proposals+tr['tracks'];print(site,'proposals',len(proposals),'tracks',len(tr['tracks']),flush=True)
    report=dict(site=site,split='modeling',vlm_calls=0,point_count=a['n'],source_sha256=a['source'],cloud_path=ob.clouds(site)[0],offset=ob.location(site),
        camera_count=len(cams),manifest_sha256=ob.sha(a['rt']/'manifest.json'),cell=a['cell'],pairs=len(proposals),tracks=len(tr['tracks']),
        hough_stats={k:v for k,v in tr.items() if k!='tracks'},rows=[])
    del a
    images=ModelingImages();ready=[];back=[]
    # Bound each second-pass point gather even in cluttered scenes.
    for first in range(0,len(seeds),80):
        batch=seeds[first:first+80];data=survey(site,batch)
        for j,(t,(x,ix)) in enumerate(zip(batch,data)):
            i=first+j;f=fit(t,x);r=round_vote(t,x)
            row=dict(index=i,method='opposed_sides' if i<len(proposals) else 'level_ridge',seed=t,fit=f,round=r,
                     point_index_sha256=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest())
            if not f['reject']:
                ph=photo(f,cams,images);row['photo']=ph
                if not ph['reject']:
                    ready.append((f,ph));back.append(i)
            report['rows'].append(row)
        del data
    for i,t in zip(back,turns(site,ready)):report['rows'][i]['turn']=t
    for row in sorted(report['rows'],key=lambda v:-v['seed']['span'])[:6]:
        if 'photo' not in row:row['seed_views']=audit_seed(row['seed'],cams,images)
    report.update(photo_candidates=len(ready),supported_bends=sum(not report['rows'][i]['turn']['reject'] for i in back),round_candidates=sum(not row['round']['reject'] for row in report['rows']))
    print(site,'multi-view arms',len(ready),'bends',report['supported_bends'],'round',report['round_candidates'],flush=True)
    save_json(out/'candidates.json',report)



def brackets(site,f,p,t):
    # All locations are measured seam positions. Post detail remains inferred.
    D=unit(np.asarray(f['axis'])[:2]);B=perp(D);w=f['width'];h=f['height'];L=f['length'];A=np.asarray(f['start'])[:2]
    arm=dict(p=A+D*L*.5,d=D,width=w,span=L,top=float(f['start'][2]+h*.5));tests=[arm]
    if not t['reject']:tests.append(end_scan(f,p,t['sign']))
    clouds=survey(site,tests);data={'arm':[],'return':[],'reject':[],'source':'inferred'}
    X=clouds[0][0];V=X[:,:2]-A;s=V@D;off=V@B;dz=X[:,2]-f['start'][2]-s*f['axis'][2]+h/2
    for k in p['joints']:
        rec=next(dict(r) for r in p['seam_candidates'] if abs(r['s']-k)<.001)
        rec.update(under_points=int(((abs(s-k)<.25)&(abs(abs(off)-w*.5)<.23)&(dz<-.1)&(dz>-.54)).sum()))
        data['arm'].append(rec)
    if len(data['arm'])<3 or sum(r['under_points']>=4 for r in data['arm'])<2:data['reject'].append('arm_bearing_uncertain')
    if t['reject']:return data
    from scipy.signal import find_peaks
    sign=t['sign'];corner=A+D*t['turn_s'];uvaxis=B*sign;cams=ob.geometry(site);imgs=ModelingImages()
    X=clouds[1][0];V=X[:,:2]-corner;s=V@uvaxis;off=V@D;dz=X[:,2]-t['zbase']-np.clip(s-t['ramp_start'],0.,t['rise'])+h
    u=np.arange(.64*w,t['turn_length']-.12,.02);b=np.arange(-.36*w,.36*w,.02)
    ribbon=corner+uvaxis*u[:,None,None]+D*b[None,:,None];z=t['zbase']+np.clip(u-t['ramp_start'],0.,t['rise'])
    xyz=np.dstack((ribbon,np.broadcast_to(z[:,None],ribbon.shape[:2])));prof=[]
    for v in t['used']:
        cam=cams[v['sequence']];path,img,digest=imgs.get(cam)
        if digest!=v['sha256'] or cam['name']!=v['name']:raise ValueError('reprojection input changed')
        ij,_=proj(cam,xyz);x,y=np.floor(ij).astype(int).transpose(2,0,1);prof.append(np.median(img[y,x],axis=(1,2)))
    hp=ndi.gaussian_filter1d(prof,5,axis=1)-ndi.gaussian_filter1d(prof,.85,axis=1)
    response=np.median(hp,axis=0);votes=ndi.maximum_filter1d(hp,5,axis=1)>5
    peaks=find_peaks(response,distance=14,prominence=7)[0];candidates=[]
    for k in peaks:
        a=u[k]
        if (a<1.1 or a>t['turn_length']-1.05 or t['ramp_start']-.5<a<t['ramp_end']+.75 or response[k]<9. or votes[:,k].sum()<3):continue
        near=(abs(s-a)<.33)&(abs(abs(off)-w*.5)<.17)&(dz<-.12)&(dz>-.78)
        if near.sum()>8:candidates.append(dict(s=a,dn=response[k],views=int(votes[:,k].sum()),under_points=int(near.sum())))
    keep=[]
    for r in sorted(candidates,key=lambda x:-x['dn']):
        if all(abs(r['s']-x['s'])>1.65 for x in keep):keep.append(r)
    data['return']=sorted(keep,key=lambda x:x['s'])
    if len(keep)<3 or np.max(np.diff([0.]+[r['s'] for r in data['return']]+[t['turn_length']]))>6.:
        data['reject'].append('return_bearing_uncertain')
    return data



class Revert(ValueError):pass

def buildings(site):
    rt=ROOT/'integrated'/site/'rt'
    return [(b['id'],*readmesh(rt/b['mesh'])) for b in ob.load(rt/'manifest.json')['objects'] if b['kind']=='building']

def seat(xy,host):
    # Clip each actual host top triangle against the foot. The difference of two
    # planes is linear: extrema occur at clipped polygon vertices, not the centre.
    from shapely.geometry import Polygon
    footprint=Polygon(xy);owners=set();area=0.;verts=[];ids={};faces=[];delta=.00035
    # In a roof valley a planar foot can float several centimetres above the
    # actual triangles. Clip the sole to each facet and weld the subdivisions.
    def insert(x,y,z):
        key=(round(float(x),8),round(float(y),8))
        if key not in ids:
            ids[key]=len(verts);verts.append([x,y,z+delta])
        if abs(verts[ids[key]][2]-z-delta)>1.e-6:raise Revert('non_single_roof')
        return ids[key]
    errors=[]
    for uid,tri,lo,hi in host:
        active=((lo<=xy.max(0))&(hi>=xy.min(0))).all(1)
        for T in tri[active]:
            p=Polygon(T[:,:2]).intersection(footprint)
            if p.area<=1.e-12:continue
            q=np.array(p.exterior.coords)[:-1]
            if p.exterior.is_ccw:q=q[::-1]
            z=np.c_[q,np.ones(len(q))]@np.linalg.solve(np.c_[T[:,:2],np.ones(3)],T[:,2])
            ring=[insert(x,y,h) for (x,y),h in zip(q,z)]
            errors.extend([verts[k][2]-h for k,h in zip(ring,z)])
            for k in range(1,len(ring)-1):faces.append([ring[0],ring[k],ring[k+1]])
            area+=p.area;owners.add(uid)
    if len(owners)!=1 or abs(area-footprint.area)>.000001:raise Revert('unsupported_or_ambiguous_foot')
    verts=np.array(verts);edges=[]
    for i in range(4):
        d=xy[(i+1)%4]-xy[i];u=verts[:,:2]-xy[i];s=u@d/(d@d)
        ix=np.flatnonzero((norm(u-np.outer(s,d))<1.e-7)&(s> -1e-7)&(s<1.+1e-7))
        if len(ix)<2:raise Revert('incomplete_sole')
        edges.append(ix[np.argsort(s[ix])])
    return verts,faces,edges,dict(host=next(iter(owners)),gap_min=min(errors),gap_max=max(errors),clipped_extrema=len(errors))

def loft(site,f,p,t,m):
    if f['reject'] or p['reject'] or m['reject']:raise Revert('upstream_veto')
    D=np.r_[unit(np.asarray(f['axis'])[:2]),0.];N=np.r_[perp(D),0.];U=np.array([0.,0.,1.]);w,h=f['width'],f['height']
    z0=t['zbase']-h/2 if not t['reject'] else (f['start'][2]+f['end'][2])/2
    O=np.r_[f['start'][:2],z0];C=[O+D*p['s0']];normals=[N]
    if not t['reject']:
        B=N*t['sign'];normal=np.r_[perp(B),0.];corner=O+D*t['turn_s'];shift=h*.5*np.tan(np.pi/8)
        C.extend([corner,corner+B*(t['ramp_start']+shift),corner+B*(t['ramp_end']+shift)+U*t['rise'],corner+B*t['turn_length']+U*t['rise']])
        normals.extend([normal]*3)
    else:C.append(O+D*p['s1'])
    C=np.array(C);dirs=unit(np.diff(C,axis=0));host=[]
    for uid,v,faces in buildings(site):
        tri=v[faces].astype(float);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);tri=tri[normal[:,2]>1e-8]
        host.append((uid,tri,tri[:,:,:2].min(1),tri[:,:,:2].max(1)))
    vertices=[];faces=[];feet=[];strips=[];rings=[]
    # Lightweight standard folded collar and two legs. Location comes from
    # image seams, dimensions of fasteners/legs are not survey measurements.
    metal=.022;leg=.078;half_band=.05
    def ring(center,k,thick=0.,miter=False):
        d=dirs[k];n=normals[k];up=np.cross(d,n);right=w*.5+thick;top=h*.5+thick
        delta=np.array([[-right,-top],[-right+leg,-top],[right-leg,-top],[right,-top],[right,top],[-right,top]])@np.stack([n,up])
        if miter:
            bisector=dirs[k]+dirs[k+1];delta-=np.outer(delta@bisector/(d@bisector),d)
        base=len(vertices);vertices.extend(center+delta);rings.append(dict(base=base,center=center,collar=thick,segment=k));return base
    def quad(a,b,c,d):faces.extend([[a,b,c],[a,c,d]])
    def band(a,b,k,kind):
        strips.append(dict(a=a,b=b,segment=k,kind=kind))
        for i in range(6):
            j=(i+1)%6;v=[a+i,a+j,b+j,b+i]
            if kind!='collar' or i not in (0,2):quad(*v);continue
            xy=np.array([vertices[index][:2] for index in v]);sole,tri,chains,foot=seat(xy,host)
            if sole[:,2].max()+.05>=min(vertices[index][2] for index in v):raise Revert('foot_clearance')
            base=len(vertices);vertices.extend(sole);faces.extend(np.array(tri)+base);bottom=[]
            for l,chain in enumerate(chains):
                chain=chain+base;bottom.append(chain[0]);faces.append([v[l],v[(l+1)%4],chain[-1]])
                for a1,a2 in zip(chain,chain[1:]):faces.append([v[l],a2,a1])
            feet.append(dict(base=bottom,upper=v,**foot))
    r=ring(C[0],0)
    for i in range(3):faces.append([5,i+1,i])
    faces.append([5,4,3])
    for k,(start,end,d) in enumerate(zip(C,C[1:],dirs)):
        marks=[]
        if k==0:marks=[O+D*a['s'] for a in m['arm']]
        elif k in (1,3):marks=[corner+B*a['s']+(U*t['rise'] if k==3 else 0.) for a in m['return'] if (a['s']<t['ramp_start'])==(k==1)]
        for center in marks:
            if (center-start)@d<.1 or (end-center)@d<.1:raise Revert('clamp_near_turn')
            for offset,thick,kind in [(-half_band,0.,'skin'),(-half_band,metal,'step'),(half_band,metal,'collar'),(half_band,0.,'step')]:
                nxt=ring(center+offset*d,k,thick);band(r,nxt,k,kind);r=nxt
        nxt=ring(end,k,miter=k+1<len(dirs));band(r,nxt,k,'skin');r=nxt
    for i in range(3):faces.append([r+5,r+i,r+i+1])
    faces.append([r+5,r+3,r+4])
    meta=dict(centers=C,width=w,height=h,feet=feet,strips=strips,rings=rings,collar_outset_m=metal,leg_width_m=leg,collar_length_m=2*half_band)
    return np.array(vertices,'f8'),np.array(faces,'i4'),meta



def exact(v,f):
    import subprocess
    tool=HERE.parent/'checks/cgal'
    # Existing read-only OFF checker: CGAL valid polygon mesh + does_self_intersect.
    text='OFF\n%d %d 0\n'%(len(v),len(f))+''.join('%.17g %.17g %.17g\n'%tuple(p) for p in v)+''.join('3 %d %d %d\n'%tuple(t) for t in f)
    cp=subprocess.run([str(tool)],input=text,capture_output=True,text=True,timeout=20)
    if cp.returncode!=0:raise Revert('invalid_cgal_mesh')
    return tuple(map(int,cp.stdout.split()))

def overlap(v,f,b,t):
    if (v.max(0)<b.min(0)).any() or (b.max(0)<v.min(0)).any():return 0
    closed,hit=exact(np.vstack((v,b)),np.vstack((f,t+len(v))))
    return int(not closed or hit)

def qa(site,v,f,meta,other):
    import trimesh
    mesh=trimesh.Trimesh(v,f,process=False);start=np.asarray(meta['centers']);tang=unit(np.diff(start,axis=0))
    edges=np.bincount(mesh.edges_unique_inverse);opens=int(np.count_nonzero(edges==1));multi=int(np.count_nonzero(edges>2));axis=[];section=[];breaks=0;changes=0
    ring={x['base']:x for x in meta['rings']};previous=None
    # Measure from exported corner coordinates. A miter is evaluated in BOTH
    # adjacent normal planes; measuring along its oblique face would overstate width.
    for strip in meta['strips']:
        a,b,k=strip['a'],strip['b'],strip['segment'];d=tang[k];n=np.r_[perp(unit(d[:2])),0.];up=np.cross(d,n)
        if previous is not None and previous!=a:breaks+=1
        previous=b
        for ix in (a,b):
            pts=v[ix+np.array([0,3,4,5])].astype(float)-start[k];q=pts@np.stack((n,up)).T
            center=norm(q.mean(0));axis.append(center);breaks+=int(center>.0001)
            nominal=np.array([meta['width'],meta['height']])+2*ring[ix]['collar']
            actual=np.array([q[1,0]-q[0,0],q[2,0]-q[3,0],q[2,1]-q[1,1],q[3,1]-q[0,1]])
            er=abs(actual-np.repeat(nominal,2)).max();section.append(er);changes+=int(er>.0001)
    closed,hit=exact(v,f);vf=v.astype('<f4');cl32,hit32=exact(vf,f)
    solid=bool(closed and cl32 and mesh.body_count==1 and mesh.euler_number==2 and mesh.is_volume and mesh.is_winding_consistent)
    if not solid or opens or multi:breaks+=1
    host=[];agents=[]
    if solid and not hit and not hit32:
        for uid,x,g in buildings(site):
            if overlap(v,f,x,g) or overlap(vf,f,x,g):host.append(uid)
        for k,(x,g) in enumerate(other):
            if overlap(v,f,x,g) or overlap(vf,f,x.astype('f4'),g):agents.append(k)
    else:host.append('unchecked')
    result=dict(axis_breaks=breaks,section_changes=changes,max_axis_error_m=max(axis),max_section_error_m=max(section),checked_sections=len(section),
        self_intersection=max(hit,hit32),closed=solid,open_edges=opens,nonmanifold=multi,host_intersections=len(host),host_conflicts=host,
        extra_conflicts=agents,vertices=len(v),faces=len(f),min_area_m2=float(mesh.area_faces.min()),volume_m3=float(mesh.volume),
        length_m=norm(np.diff(start,axis=0)).sum(),turn_degrees=np.degrees(np.arccos(np.clip(np.sum(tang[1:]*tang[:-1],axis=1),-1,1))),
        cgal_sha256=ob.sha(HERE.parent/'checks/cgal'),precision=['float64','float32'],reject=[])
    if breaks or changes or hit or hit32 or not solid or mesh.area_faces.min()<=0:result['reject'].append('topology_or_section')
    if host or agents:result['reject'].append('clash_or_unchecked')
    return result



def project_mesh(cams,imgs,v,meta,p,t):
    # Sample the actual upper strip edges of the deliverable (including collars),
    # not a proxy axis or bounding box. Missing/outside depths cast no positive vote.
    pts=[];legs=[];w=meta['width'];across=np.linspace(-.20,w+.20,57)
    for strip in meta['strips']:
        if strip['kind']=='step':continue
        a,b=strip['a'],strip['b'];x=v[[a+5,a+4]];y=v[[b+5,b+4]]
        n=max(1,int(np.ceil(norm((y-x).mean(0))/.08)));mid=(np.arange(n)+.5)/n
        q=x+(y-x)*mid[:,None,None];pts.append(q[:,0,None]+(q[:,1,None]-q[:,0,None])*(across/w)[None,:,None]);legs.extend([strip['segment']]*n)
    xyz=np.vstack(pts);legs=np.asarray(legs);mid=xyz[:,len(across)//2];inside=(across>.18*w)&(across<.82*w)
    trials=p['used']+t.get('used',[]);named={r['name']:r for r in trials}
    a={k:np.array([c[k] for c in cams]) for k in ('R','C','K','shape')};corners=v[np.unique(np.r_[v.argmin(0),v.argmax(0)])]
    uv,z=project(a,corners[None]);full=((uv>5)&(uv<a['shape'][:,None,::-1]-5)).all((1,2))&(z.min(1)>0)
    dist=norm(a['C']-mid.mean(0));order=np.argsort(dist/a['K'][:,0,0],kind='stable')
    chosen={i for i,c in enumerate(cams) if c['name'] in named};chosen.update(order[full[order]][:6]);matches=[];errors=[];views=[];all_grad=[]
    for i in sorted(chosen):
        c=cams[i];uv,z=proj(c,xyz);ok=(z>0)&np.all((uv>.5)&(uv<np.array(c['shape'][::-1])-.5),axis=2);avail=ok.all(1)
        if avail.sum()<10:continue
        path,img,digest=imgs.get(c);depth=ob.depth(c)
        if c['name'] in named and named[c['name']]['sha256']!=digest:raise Revert('photo_changed')
        x,y=np.floor(uv[avail]).astype(int).transpose(2,0,1);z2=depth[y,x][:,inside];diff=z2-z[avail][:,inside];valid=z2>0
        support=abs(diff)<.18;vote=np.zeros(len(xyz),bool);vote[avail]=support.mean(1)>.55;matches.append(vote)
        rgb=img[y,x].astype('f4');grad=abs(rgb[:,2:]-rgb[:,:-2]).mean(2);residual=[];flags=[];counts=[]
        for sign in (0,1):
            near=np.flatnonzero(abs(across[1:-1]-sign*w)<.18)
            peak=near[np.argmax(grad[:,near],axis=1)];ix=np.arange(len(peak));active=(grad[ix,peak]>12)&vote[avail]
            pred,_=proj(c,xyz[avail,0]+(xyz[avail,-1]-xyz[avail,0])*((.20+w*sign)/(w+.40)))
            err=norm(uv[avail][ix,peak+1]-pred);residual.extend(err[active]);counts.append(int(active.sum()))
            flags.append(np.zeros(len(legs),bool));flags[-1][avail]=active&(err<=5.)
        all_grad.append(flags);errors.extend(residual)
        q,zv=proj(c,v);box=np.r_[np.floor(q.min(0)),np.ceil(q.max(0))].astype(int)
        views.append(dict(camera=c['name'],sequence=c['sequence'],role=c['role'],sha256=digest,original=str(path),depth_sha256=c['sha256'],
             R=c['R'],C=c['C'],K=c['K'],shape=c['shape'],uv_box=box,frame_stations=int(avail.sum()),mesh_in_frame=bool(zv.min()>0 and (box[:2]>=0).all() and (box[2:]<=c['shape'][::-1]).all()),
             matched_stations=int(vote.sum()),fraction=vote.mean(),valid_depth=valid.mean(),depth_match=support.mean(),depth_in_front=((diff<-.18)&valid).mean(),
             depth_behind=(diff>.18).mean(),edge_hits=counts,edge_med_px=pct(residual,50) if residual else None,
             edge_p90_px=pct(residual) if residual else None,gsd=float(dist[i]/c['K'][0,0])))
    if not matches:return dict(reject=['no_mesh_projection'])
    hit=np.sum(matches,axis=0)>=2;edge=np.sum(all_grad,axis=0)>=2
    leg={str(k):hit[legs==k].mean() for k in np.unique(legs)}
    result=dict(reject=[],stations=len(hit),depth_two=hit.mean(),segment_depth_two=leg,ramp_depth_two=leg.get('2'),edge_two=edge.mean(1),
        edge_samples=len(errors),edge_med_px=pct(errors,50) if errors else None,edge_p90_px=pct(errors) if errors else None,
        views=sorted(views,key=lambda x:(not x['mesh_in_frame'],-x['fraction'],x['gsd'])))
    if len(matches)<3 or hit.mean()<=.90 or min(leg.values())<=.65:result['reject'].append('mesh_depth')
    if not errors or result['edge_med_px']>=4 or min(result['edge_two'])<.65:result['reject'].append('mesh_silhouette')
    return result



def panels(out,key,cams,imgs,v,f,projection):
    from PIL import Image
    selected=[q for q in projection['views'] if q['mesh_in_frame'] and q['fraction']>.75 and q['edge_med_px'] is not None]
    if len(selected)<2:raise Revert('two_full_views_unavailable')
    for n,rec in enumerate(selected[:3]):
        cam=cams[rec['sequence']];path,img,digest=imgs.get(cam);uv,z=proj(cam,v)
        if cam['name']!=rec['camera'] or digest!=rec['sha256'] or z.min()<=0:raise Revert('camera_changed')
        x0,y0,x1,y1=rec['uv_box'];pad=70;x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(img.shape[1],x1+pad);y1=min(img.shape[0],y1+pad)
        raw=img[y0:y1,x0:x1];mask=np.zeros(raw.shape[:2],'u1');xy=np.rint(uv-[x0+.5,y0+.5]).astype('i4')
        for tri in xy[f]:cv2.fillConvexPoly(mask,tri,255)
        outlines,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);overlay=raw.copy();cv2.drawContours(overlay,outlines,-1,(12,244,221),1,cv2.LINE_AA)
        pair=key+'_view'+str(n+1)+'.png';Image.fromarray(np.concatenate((raw,overlay),axis=1)).save(out/pair,compress_level=3)
        rec.update(pair=pair,crop_xyxy=[x0,y0,x1,y1],overlay='cyan: mesh silhouette projection; no claim of per-pixel visibility')
    save_json(out/(key+'_views.json'),selected);return selected

def publish(out):
    out=Path(out).resolve()
    if HERE not in out.parents or (out/'patch.json').exists():raise ValueError('fresh output required')
    report=ob.load(out/'candidates.json');site=report['site'];rt=ROOT/'integrated'/site/'rt'
    if out.name!=site or report['split']!='modeling' or ob.sha(rt/'manifest.json')!=report['manifest_sha256'] or ob.clouds(site)[1]!=report['source_sha256']:raise ValueError('stale upstream')
    manifest=ob.load(rt/'manifest.json');cams=ob.geometry(site);imgs=ModelingImages();used=[];extras=[];rows=[]
    if not all(c['role']=='modeling' for c in cams) or 'metal' not in manifest['material_names']:raise ValueError('adapter')
    for row in report['rows']:
        index=row['index'];key='AX%04d'%(index+1);f=row['fit'];p=row.get('photo',{});t=row.get('turn',{})
        rec=dict(index=index,method=row['method'],span=row['seed']['span'],round_veto=row['round']['reject'],reject=list(f['reject'])+list(p.get('reject',[])))
        rows.append(rec)
        if rec['reject']:continue
        if not p or not t:raise ValueError('untracked candidate')
        for k in ('axis','start','end'):f[k]=np.array(f[k])
        try:
            m=brackets(site,f,p,t);v,faces,meta=loft(site,f,p,t,m);stats=qa(site,v,faces,meta,used)
            if stats['reject']:rec.update(qa=stats,reject=stats['reject']);continue
            projection=project_mesh(cams,imgs,v,meta,p,t)
            if projection['reject']:rec.update(projection=projection,reject=projection['reject']);continue
            uid={foot['host'] for foot in meta['feet']}
            if len(uid)!=1 or not uid.issubset(manifest['entities']):raise Revert('ambiguous_roof')
            views=panels(out,key,cams,imgs,v,faces,projection)
        except Revert as e:
            rec['reject']=[str(e)];continue
        host=next(iter(uid));np.savez(out/(key+'.npz'),v=v,f=faces);used.append((v,faces))
        e=dict(source='inferred',shape='rectangular_rooftop_duct',host=host,split='modeling',candidate_index=index,
            method='global constant section / depth-verified seam vote / clipped inferred bearing',
            material_basis='neutral bright panels + repeated transverse seams on measured duct; not a chemical or gas identification',
            length_m=stats['length_m'],width_m=f['width'],height_m=f['height'],turns_deg=stats['turn_degrees'],
            axis_breaks=stats['axis_breaks'],section_changes=stats['section_changes'],feet=len(meta['feet']),
            exposure_count=len(projection['views']),depth_two=projection['depth_two'],edge_median_px=projection['edge_med_px'],edge_p90_px=projection['edge_p90_px'],
            camera=[r['camera'] for r in views[:2]],mesh_sha256=ob.sha(out/(key+'.npz')),detail=key+'.json',views=key+'_views.json')
        save_json(out/e['detail'],dict(id=key,site=site,source='inferred',fit=f,arm_photo=p,turn=t,brackets=m,geometry=meta,qa=stats,mesh_reprojection=projection,
            measurements='Modeling-only metric cloud; seam and width positions from observations. Template collar/foot thickness and hidden portions inferred. No equipment beyond wider terminal.',
            candidate_sha256=ob.sha(out/'candidates.json')))
        extras.append(dict(id=key,kind='pipe',material='metal',mesh=key+'.npz',parent=host,evidence=e));rec.update(id=key,evidence=e)
    summary=dict(site=site,vlm_calls=0,split='modeling',rows=rows,accepted=len(extras),fallback=len(rows)-len(extras),
        accepted_source={'inferred':len(extras),'observed':0},camera_count=len(cams),point_count=report['point_count'],hough_stats=report['hough_stats'],
        source_sha256=report['source_sha256'],source_code_sha256=ob.sha(Path(__file__)),rejections=dict(Counter(k for r in rows for k in r['reject'])),
        length_m=sum(x['evidence']['length_m'] for x in extras),round_geometry='no passing round vote' if not report['round_candidates'] else 'round vote awaiting separate confirmation; excluded',
        status='candidate' if extras else ('no_verified_candidate' if rows else 'no_seed'),
        scope='Modeling-set internal fit; hypotheses, not a source object count, independent recall or scene acceptance.')
    save_json(out/'report.json',summary);save_json(out/'patch.json',dict(site=site,extras=extras))
    print(site,'published',len(extras),'fallback',summary['fallback'],'length',summary['length_m'],flush=True)
