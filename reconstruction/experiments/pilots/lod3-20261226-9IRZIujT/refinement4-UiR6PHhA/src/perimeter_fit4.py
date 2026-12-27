"""Metric bright coping candidates. Multi-view signed gradients, then independent MVS support.
Work entirely inside the calibrated primary-only strips captured before fitting.
"""
from perimeter_cameras4 import *
from scipy.ndimage import maximum_filter1d
import itertools
def ref_indices(r,rec):
    step=np.asarray(rec['step']);low=np.asarray(rec['offset'])
    return low,step,float(r['length']),float(r['crest'][1])
def albedo(data):
    # Use the achromatic highlight. A blue, saturated border alone cannot create a bright cap.
    color=data['pixels'].astype('f')
    gray=.57*color.mean(3)+.43*color.min(3)
    ok=data['valid']
    # Difference of samples 7.5 cm apart in the metric reference plane.
    smooth=np.stack([cv2.GaussianBlur(s,(5,5),1.)for s in gray])
    grad=np.zeros_like(gray)
    grad[:,2:-2]=smooth[:,4:]-smooth[:,:-4]
    ok=np.stack([cv2.erode(v.astype('u1'),np.ones((8,3),'u1'))>0 for v in ok])
    grad[~ok]=0.
    return smooth,grad,ok
def profile_bank(arr,g,valid,r,rec):
    off,step,L,initial=ref_indices(r,rec);H,W=g.shape[1:]
    slopes=np.arange(-16,17)*min(.015,.068/L)
    t0=np.arange(H)[:,None]
    # The slope of a line is invariant between two horizontal rectifications.
    u,v=np.meshgrid(np.linspace(.06,.94,52,dtype='f')*L,np.arange(H,dtype='f'))
    left0=(u-off[0])/step[0]
    table=np.empty((len(slopes),len(g),H,4),np.float32)
    for i,b in enumerate(slopes):
        y=(v+(u-L*.5)*b/step[1]).astype('f')
        x=left0.astype('f')
        for j,mat in enumerate(g):
            signal=cv2.remap(mat,x,y,cv2.INTER_LINEAR)
            mask=cv2.remap(valid[j].astype('u1'),x,y,cv2.INTER_NEAREST)
            brightness=cv2.remap(arr[j],x,y,cv2.INTER_LINEAR)
            # Ignore accidental short high-contrast features that cross the profile.
            xp=np.maximum(0.,signal).clip(0.,62)/62
            xn=np.maximum(0.,-signal).clip(0.,62)/62
            table[i,j,:,0]=(xp*.66+.34*(signal>12)).mean(1)
            table[i,j,:,1]=(xn*.66+.34*(signal< -12)).mean(1)
            table[i,j,:,2]=(brightness*mask).sum(1)/np.maximum(1,mask.sum(1))
            table[i,j,:,3]=mask.mean(1)
    return slopes,table
def fit_line(data,r,rec,slopes,bank):
    offset,step,L,initial=ref_indices(r,rec)
    eye=data['eye'];q=np.arange(len(eye))
    # Only infer a small correction to the MVS relative height. All distances are metric.
    rise=np.arange(-9,10)*.027+initial
    rise=rise[(rise>=.125)&(rise<=1.51)]
    if not len(rise)or min(eye[:,2])<max(rise)+1.:return
    outer=np.arange(-5,21)*.025;thick=np.arange(5,17)*.025
    span=thick[None,None,:]
    a=outer[None,:,None];H=bank.shape[2]
    # Search shared world coordinates for both sides across all camera strips.
    weight=np.clip((eye[:,2]-initial)/np.maximum(2,length(eye-[.5*L,.1,initial])),0,1)**.52
    beta=(initial-rise[:,None])/(eye[None,:,2]-rise[:,None])
    inv=1-beta;record=None
    for i,slope in enumerate(slopes):
        center=eye[:,1]-slope*(eye[:,0]-L/2)
        start=((inv[:,:,None]*outer+beta[:,:,None]*center[None,:,None])-offset[1])/step[1]
        finish=start[:,:,:,None]+inv[:,:,None,None]*(thick/step[1])
        def at(t,j):
            # Linear interpolation of the metric response field.
            t=t.clip(.0001,H-1.0001);k=t.astype(np.int32);f=t-k
            cam=q.reshape((1,-1)+(1,)*(t.ndim-2))
            return bank[i,cam,k,j]*(1-f)+bank[i,cam,k+1,j]*f
        p=at(start,0)[:,:,:,None];w=at(finish,1)
        inside=at((start[:,:,:,None]+finish)*.5,2)
        visible=(at(start,3)[:,:,:,None]>.40)&(at(finish,3)>.4)
        pair=(.48*np.minimum(p,w)+.26*(p+w))
        score=(.73+.27*np.clip((inside-66)/116,0.,1))*pair*visible*weight[None,:,None,None]
        # Some slopes can be seen by very few cameras. Keep the top four and the median.
        top=np.sort(score,axis=1)
        disc=.66*top[:,-min(len(eye),4):].mean(1)+.34*top[:,len(eye)//2]
        disc-=.032*np.abs(rise[:,None,None]-initial)/.18+.018*abs(slope)/.1
        disc-=.035*np.maximum(a-.30,0.)/.22+.03*abs(span-.23)/.21
        h,t,w0=np.unravel_index(disc.argmax(),disc.shape);v=disc[h,t,w0]
        if record is None or v>record['quality']:
            record=dict(quality=float(v),rise=float(rise[h]),offset=float(outer[t]),width=float(thick[w0]),slope=float(slope),
                individual=np.round(score[h,:,t,w0],4))
    return record
def probe(s,data,rec,r,signals,x,t,h):
    # Map the same world locations to each camera's reference plane. There is no image averaging here.
    low,step,L,init=ref_indices(r,rec)
    C=data['eye'];beta=(init-h)/(C[:,2]-h)
    pos=x[None,:]*(1-beta[:,None])+C[:,0,None]*beta[:,None]
    y=s['offset']+(x-L/2)*s['slope']
    phi=(y[None,None,:]+np.asarray(t)[None,:,None])*(1-beta[:,None,None])+C[:,1,None,None]*beta[:,None,None]
    xv=np.broadcast_to(((pos-low[0])/step[0])[:,None,:],phi.shape).astype('f')
    yv=((phi-low[1])/step[1]).astype('f')
    return np.stack([cv2.remap(img,a,b,cv2.INTER_LINEAR)for img,a,b in zip(signals,xv,yv)])
def robust(s,r,rec,data,signals,grad,ok):
    L=r['length'];x=np.linspace(.045,L-.045,max(36,min(351,int(np.ceil(L/.055)))))
    w,h=s['width'],s['rise'];slope=s['slope']
    offsets=np.r_[-.025,0.,.025];xx=np.r_[offsets,w+offsets]
    y=probe(s,data,rec,r,grad,x,xx,h)
    bright=probe(s,data,rec,r,signals,x,[-.11,w*.5,w+.11],h)
    valid=probe(s,data,rec,r,ok.astype('f'),x,xx,h)
    p=y[:,:3].max(1);q=-y[:,3:].min(1)
    a=bright[:,1]-bright[:,0];b=bright[:,1]-bright[:,2]
    visible=(valid.min(1)>.85)
    obj=visible&(bright[:,1]>58)&(p>11)&(q>11)&(a>9)&(b>9)
    soft=visible&(((p>19)&(a>17))|((q>19)&(b>17)))&(p> -5)&(q> -5)
    per_view=obj.mean(1);weak=soft.mean(1)
    selected=(per_view>.27)|((per_view>.16)&(weak>.58))
    dirs=data['eye']-[L*.5,s['offset']+w*.5,h]
    dirs/=np.maximum(1.e-8,length(dirs)[:,None])
    angles=np.where(selected)[0];pair=dirs[angles]
    baseline=float(length(pair[:,None]-pair[None,:]).max())if len(pair)>1 else 0
    transversal=float(np.ptp((pair[:,1]-slope*pair[:,0])/pair[:,2]))if len(pair)>1 else 0
    support=obj[selected].sum(0);soft_count=soft[selected].sum(0)
    coverage=(support>=2)&(soft_count>=3)
    s.update(camera_fraction=per_view,side_fraction=weak,positions=angles,baseline=baseline,across=transversal,
             paired_fraction=coverage.mean(),dual=int((per_view>.4).sum()))
    return x,coverage
def support(s,data,r,rec,x,lines):
    pts=data['points'];L=r['length']
    idx=pts[:,3].astype(int)
    width=s['width'];h=s['rise']
    rel=pts[:,1]-(s['offset']+s['slope']*(pts[:,0]-.5*L))
    side=(rel>-.045)&(rel<width+.045)
    inward=(rel>width+.39)&(rel<width+1.19)
    outer=(rel<-.22)&(rel>-.64)
    bins=max(8,int(L/.26))
    by=np.floor(pts[:,0]*bins/L).astype(int);all_pts=(by>=0)&(by<bins)
    levels=np.full((len(data['eye']),bins,3),np.nan)
    for i,subset in enumerate([side,inward,outer]):
        sub=np.where(subset&all_pts)[0]
        if not len(sub):continue
        code=idx[sub]*bins+by[sub];st=np.argsort(code)
        groups=np.split(sub[st],np.where(np.diff(code[st]))[0]+1)
        for group in groups:
            if len(group)<2:continue
            f=group[0]
            levels[idx[f],by[f],i]=np.median(pts[group,2])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        truth=np.nanmedian(levels,axis=0)
        z1,z2,z3=truth.T
        view_top=np.nanmedian(levels[:,:,0],axis=1)
        rise=z1-z2
        vertical=np.nanmedian(rise);incl=np.nanmedian(z1);room=np.nanmedian(z2)
        med=np.nanmedian(abs(z1-incl))
    # Prevent unsupported steps at the edge of a higher adjacent roof.
    valid=np.isfinite(z1)&np.isfinite(z2)
    compatible=valid&(rise>.10)&(z1>.055)&(abs(z1-h)<.185)&(~np.isfinite(z3)|(z1-z3>-.06))
    confirmed=np.isfinite(view_top)&(abs(view_top-h)<.205)
    def safe(x):return np.round(np.nan_to_num(x,nan=-9.),4)
    s.update(heights=safe(truth),top=safe(incl),measured_step=safe(vertical),inner=safe(room),deviation=safe(med),
             view_tops=safe(view_top),depth_frames=np.where(confirmed)[0],depth_supported=compatible.mean(),
             median_supported=valid.mean(),peak_count=int(np.sum(np.isfinite(view_top))))
    score1=np.convolve(lines.astype(float),np.ones(7)/7,mode='same')>=.41
    depth_near=maximum_filter1d(compatible.astype('u1'),size=3)[(x*bins/L).astype(int).clip(0,bins-1)]
    joint=score1&(depth_near>0)
    s['joint_ratio']=float(joint.mean());s['support_x']=np.round(x,4);s['support_joint']=joint.astype('i')
    good=intervals(joint)
    if len(good):s['longest']=float(max(x[j-1]-x[i]for i,j in good))
    else:s['longest']=0.
    return s
def solve(folder,manifest,rail,cfg):
    need(digest(folder/cfg['file'])==cfg['sha'],'changed strip')
    with np.load(folder/cfg['file']) as f:d=dict(f)
    need(len(d['eye'])==len(manifest['views']),'missing observations')
    if len(d['eye'])<3:return dict(skip='few primary views')
    a,g,valid=albedo(d);slopes,bank=profile_bank(a,g,valid,rail,cfg)
    res=fit_line(d,rail,cfg,slopes,bank)
    if res is None:return dict(skip='no valid height samples')
    x,ij=robust(res,rail,cfg,d,a,g,valid)
    support(res,d,rail,cfg,x,ij)
    res['primary']=[manifest['views'][i]['i']for i in res['positions']]
    res['depth_primary']=[manifest['views'][i]['i']for i in res['depth_frames']]
    res['edge']=rail['seq'];res['strip']=cfg['sha']
    return res
def search(label,outname):
    d=D/'perimeter'/label;src=d/'strips_index.json';book=load(src)
    base=load(d/'survey.json')
    need(book['source']==digest(d/'survey.json')and book['code']==digest(SOURCE/'src/perimeter_cameras4.py'),'unregistered strips')
    code=digest(Path(__file__));entries={};count=0
    for key,h in book['rows'].items():
        folder=d/key;observations=load(folder/'strips.json');status=load(folder/'scan.json')
        need(h==digest(folder/'strips.json')and observations['source']==digest(folder/'scan.json')==base['rows'][key],'wrong strips')
        keep=folder/(outname+'.json')
        if keep.exists():
            result=load(keep);need(result['code']==code and result['manifest']==h,'preexisting model changed')
        else:
            result=dict(code=code,manifest=h,key=key,prior=status['prior'],rails=[])
            for cfg in observations['records']:
                r=status['rows'][cfg['seq']];s=solve(folder,observations,r,cfg)
                result['rails'].append(s)
                if 'skip' in s:print(key,s['skip'],flush=True);continue
                print('%s #%2d q=%.2f support=(%d,%.2f,%.2f) w%.2f d%.2f z(%.2f %.2f %.2f) L%.2f/%.2f'%(key,r['seq'],s['quality'],len(s['positions']),s['paired_fraction'],s['depth_supported'],
                      s['width'],s['offset'],s['rise'],s['top'],s['inner'],s['longest'],r['length']),flush=True)
            write(keep,result)
        entries[key]=digest(keep);count+=len(result['rails'])
    write(d/(outname+'_index.json'),dict(code=code,src=digest(src),rows=entries))
    print('EDGE FITS',count,'in',len(entries))
if __name__=='__main__':search(*sys.argv[1:3])
