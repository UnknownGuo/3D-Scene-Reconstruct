"""Parametric roof segments fitted from the spatial training fold, with support and uncertainty per component."""
from rhythm import *
import rim
from scipy.ndimage import label
def runs(vals,cut,d,minsize):
    v=smooth(vals.astype(float),max(.08/d,.8))
    # estimate crossing with sub-bin accuracy
    lab,n=label(v>=cut);res=[]
    for k in range(1,n+1):
        i=np.flatnonzero(lab==k);l=i[0];r=i[-1]
        start=(l if not l else l-(v[l]-cut)/max(1.e-7,v[l]-v[l-1]))*d
        end=(r if r+1==len(v) else r+(v[r]-cut)/max(1.e-7,v[r]-v[r+1]))*d
        if end-start>=minsize:res.append([start,end])
    return np.reshape(res,(-1,2))
def bands(x,flag,good,limit,d,threshold,minsize):
    iz=np.rint(x/d).astype(int).clip(0,int(np.ceil(limit/d)))
    def count(g):return smooth(np.bincount(iz[g],minlength=int(np.ceil(limit/d))+1).astype(float),.145/d)
    return runs(count(good&flag)/np.maximum(1.,count(good)),threshold,d,minsize)
def mask(z,ranges,delta=0):
    return np.any([(z>=a+delta)&(z<=b-delta) for a,b in ranges],axis=0) if len(ranges) else np.zeros(len(z),bool)
def resample(anchors,values,maxerr=.02):
    # Polygonal simplification of a 1D elevation profile, preserving break heights
    def split(lo,hi):
        if hi-lo<2:return [lo]
        x=anchors[lo:hi+1]
        residual=abs(values[lo:hi+1]-np.interp(x,anchors[[lo,hi]],values[[lo,hi]]))
        i=lo+int(np.argmax(residual))
        if residual[i-lo]<=maxerr:return [lo]
        return split(lo,i)+split(i,hi)
    idx=split(0,len(anchors)-1)+[len(anchors)-1]
    return np.array([anchors[idx],values[idx]])
def addtrend(p,us,vs):
    return np.interp(us,*p['along'])+np.interp(vs,*p['cross'])
def relief_rows(T,pr,x,z,rr,valid,cross_range,cols,high,period,troughs,verbose=False,separate=False):
    u,v=x.T;W,H=T['extent'];d=.05
    raised=rr>(.54 if high else .20)
    if separate:raised &= rr<.76
    rows=bands(v,raised,valid&mask(u,cols,.48)&cross_range,H,d,.50 if high else .42,.68)
    rows=rows[(rows[:,1]-rows[:,0]<period*.78)]
    if verbose:print('rows',high,rows)
    if len(rows)==0:return [],[]
    # Estimate each start/end from residual support. Fit equally spaced rows only if justified by valley spacing.
    if high:
        vt=troughs[np.argmin(abs(rows.mean(1)[:,None]-troughs[None,:]-.55*period),axis=1)]
        starts=vt+np.median(rows[:,0]-vt);ends=vt+np.median(rows[:,1]-vt)
        rows=np.c_[starts,ends]
    out=[];hyp=[]
    for i,(l,h) in enumerate(rows):
        core=mask(u,cols,.48)&valid
        scan=(v>l-.32*period)&(v<h+.20*period)&core
        ax=np.arange(l-.29*period,h+.19*period,d)
        if high:
            # Pool repeated bays aligned to the same trough. Only within the training set.
            shift=np.argmin(abs(v[:,None]-rows.mean(1)[None,:]),axis=1)
            va=v-rows[:,0][shift]+l
            use=core&(va>ax.min())&(va<ax.max())&(abs(v-rows.mean(1)[shift])<.49*period)
        else:
            use=scan;va=v
            if separate:use=use&(rr<.76)
        b=binmed((va[use]-ax.min())/d,rr[use],len(ax))
        b=smooth(b,1.35)
        # Limits of the measured cap. A separate side face closes the surgical cut at a vertical discontinuity.
        cand=np.flatnonzero((b>(.11 if high else .16))&(ax>=l-.205*period)&(ax<=h+.1*period))
        if len(cand)<4:continue
        lo,hi=cand[0],cand[-1]
        if separate:
            # Low skylights terminate at a trough even if a higher cross-running object
            # causes noncontiguous residual peaks inside the same scan.
            groups=np.split(cand,np.flatnonzero(np.diff(cand)>1)+1)
            main=min(groups,key=lambda idx:abs(np.median(ax[idx])-.5*(l+h)))
            if len(main)<7:continue
            lo,hi=main[0],main[-1]
        if high:
            cliff=np.argmin(np.gradient(b)[np.flatnonzero(ax>=h-.25)])+np.flatnonzero(ax>=h-.25)[0]
            if abs(ax[cliff]-h)<.3:hi=cliff
        xa=ax[lo:hi+1]; dz=np.maximum(.06,b[lo:hi+1])
        if high and len(dz)>=5:
            # Correct MVS mixing at the vertical wall by extending the cap's local tangent to the break.
            ztop=dz+np.interp(xa,*pr['cross'])
            pre=ztop[(xa>=xa[-1]-.50)&(xa<=xa[-1]-.15)]
            if len(pre):
                ztop[xa>=xa[-1]-.25]=np.median(pre)
                dz=ztop-np.interp(xa,*pr['cross'])
        profile=resample(xa,dz,.026)
        for j,(a,e) in enumerate(cols):
            sel=(u>=a+.2)&(u<=e-.2)&(v>=xa[0])&(v<=xa[-1])
            total=((e-a-.4)*(xa[-1]-xa[0]))*len(z)/(W*H)
            if not sel.any():continue
            dif=rr[sel]-np.interp(v[sel],*profile)
            aligned=abs(dif)<(.27 if high else .19)
            n=int(aligned.sum())
            if n<max(10,total*.1):continue
            corr=np.clip(np.median(dif[aligned]),-.055,.055)
            cap=profile.copy();cap[1]=np.maximum(.05,cap[1]+corr)
            meta=dict(kind='monitor' if high else 'strip',row=i,col=j,x=[a,e],y=[xa[0],xa[-1]],dz=cap,
                      n=int(sel.sum()),matching=n,support=n/total,expected_markers=total,local_fraction=n/int(sel.sum()),
                      support_meaning='density relative to uniform projected sampling, may exceed one',span=[e-a,xa[-1]-xa[0]],source='inferred')
            (out if n>=.58*total else hyp).append(meta)
    return out,hyp
def learn(P,X,verbose=False):
    T=frame(P,X);p=trend(T,X);uv=local(T,X);u,v=uv.T;W,H=T['extent'];z=X[:,2]
    peaks=p['troughs']
    need(len(peaks)>=4,'No reliable series of roof valleys')
    period=np.median(np.diff(peaks))
    need(np.max(abs(np.diff(peaks)-period))<.12*period,'Irregular bay spacing')
    m,b=np.polyfit(np.arange(len(peaks)),peaks,1);tr=b+m*np.arange(len(peaks));period=m
    valid=(u>1.6)&(u<W-1.6)&(v>1.5)&(v<H-1.5)
    au=p['u']; dz=p['along'];a0=np.interp(au,au[(au>3.)&(au<W-2.5)],dz[(au>3.)&(au<W-2.5)])
    along=resample(au,a0,.018)
    # Keep crests and valleys explicit. No assumed number of structural bays.
    ay=p['v'];cross=resample(ay,p['cross'],.026)
    R=dict(T=T,along=along,cross=cross,troughs=tr,period=period,kind='parallel')
    rr=z-addtrend(R,u,v)
    main=(v>tr[0])&(v<tr[-1]);rows=bands(v,rr>.52,valid&main,H,.05,.26,.82)
    cols=bands(u,rr>.47,valid&mask(v,rows,.26),W,.05,.50,2.)
    need(len(cols)>=2,'Absent repeated cap columns')
    width=np.median(np.diff(cols,axis=1))
    cols=cols[abs(np.diff(cols,axis=1).ravel()-width)<.3*width]
    need(len(cols)>=2,'Insufficient repeated spans')
    if verbose:print('troughs',tr,'columns',cols)
    high,hyp=relief_rows(T,R,uv,z,rr,valid,main,cols,True,period,tr,verbose)
    low,hyp2=relief_rows(T,R,uv,z,rr,valid,(v>tr[-1]+.2*period)|(v<tr[0]-.2*period),cols,False,period,tr,verbose)
    def conflicts(Q):
        return any(min(a['x'][1],b['x'][1])-max(a['x'][0],b['x'][0])>1.e-4 and
            min(a['y'][1],b['y'][1])-max(a['y'][0],b['y'][0])>1.e-4 for i,a in enumerate(Q)for b in Q[:i])
    if conflicts(low+hyp2):
        R['overlapping_strips_before']=[[t['col'],t['y'],t['support']]for t in low+hyp2]
        low,hyp2=relief_rows(T,R,uv,z,rr,valid,(v>tr[-1]+.2*period)|(v<tr[0]-.2*period),cols,False,period,tr,verbose,True)
        need(not conflicts(low+hyp2),'repeated strip conflict')
    # Infer the rim width separately from the interior roof. Do not mistake the adjacent catchment for the parapet top.
    dist=sh.distance(P.exterior,sh.points(X[:,:2]))
    edge=z[(dist<.55)&(z>np.median(z))]
    need(len(edge)>40,'no evidence for a raised rim')
    cap=np.quantile(edge,.78)
    band=(dist<1.4)&(abs(z-cap)<.16)
    wid=np.quantile(dist[band],.78)
    R.update(columns=cols,parts=high+low,optional=hyp+hyp2,rim=[wid,cap],sides=rim.infer(P,T,X),extent=[W,H])
    return R
def predict(R,P,xy,optional=False,detail=False):
    u,v=local(R['T'],xy).T;z=addtrend(R,u,v);idx=np.zeros(len(z),int)
    for i,q in enumerate(R['parts']+(R['optional'] if optional else [])):
        sel=mask(u,[q['x']])&mask(v,[q['y']])
        z[sel]+=np.interp(v[sel],*q['dz']);idx[sel]=i+1
    a,b,c,d=rim.limits(R);edge=(u<a)|(u>b)|(v<c)|(v>d)
    z[edge]=rim.cap_height(R,u[edge],v[edge]);idx[edge]=-1
    return (z,idx) if detail else z
if __name__=='__main__':
    case,j,A=runtime();P=sh.from_geojson(case['roof'])
    for f in [-1,0,1,2]:
        ok=A['fold']!=f; U=A['U'];X=U[ok];V=U[~ok] if f>=0 else U;R=learn(P,X,f==-1)
        print('fold',f,'parts',len(R['parts']),len(R['optional']),'rim',R['rim'])
        print('weak',[(q['kind'],q['row'],q['col'],round(float(q['support']),2)) for q in R['optional']])
        if f==-1:
            save('bays.json',R)
            print('examples',R['parts'][0],R['parts'][-1])
        for opt in (False,True):
            z=predict(R,P,V[:,:2],opt)
            print('visible+opt' if opt else 'visible only',np.percentile(abs(z-V[:,2]),[50,80,90,95,98]).round(4))
