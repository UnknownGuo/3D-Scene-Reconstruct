"""Reconstruct display supports from separate stereo checks without revising E or measured elevations."""
from basis import *
from terrain import constrained
from objects import raster
from seat import contact,corners
import shutil
def stereo(s,a,p,W):
    root=target(s);sw=np.load(root/'gap_sweep.npz');src=np.load(root/'gap_sources.npz')
    assert np.array_equal(sw['loc'],src['loc'])
    assert np.array_equal(sw['names'],src['names'])
    ix=tuple(sw['loc'].T);j,i=ix
    z=sw['z'];g=sw['offset']
    yy=np.arange(len(z))
    rgb=src['rgb'];fl=src['flags']
    rk=sw['i'].astype(int);rl=sw['j'].astype(int)
    f=fl[yy,rk]|fl[yy,rl]
    col1=rgb[yy,rk].astype(float);col2=rgb[yy,rl].astype(float)
    col=(col1+col2)*.5
    mean_diff=np.mean(abs(col1-col2),1)
    # The two image patches must agree in brightness as well as in fine detail.
    ok=(sw['first']>=.81)&(sw['margin']>=.072)&(sw['angle']>5.0)&(mean_diff<34.)
    ok&=(abs(g)<3.91)&(rk!=rl)&((f&97)==0)
    H,W0=a['h'].shape
    # Spatial check uses matching peaks only. No heights from controls are involved.
    def coherent(mask):
        region=np.full((H,W0),np.nan);region[j[mask],i[mask]]=z[mask]
        count=np.zeros_like(i)
        for dy in range(-2,3):
            for dx in range(-2,3):
                if dx==dy==0:continue
                h=region[np.clip(j+dy,0,H-1),np.clip(i+dx,0,W0-1)]
                count+=((abs(h-z)<.34+.05*np.hypot(dx,dy))&(j+dy>=0)&(i+dx>=0)&(j+dy<H)&(i+dx<W0))
        return count
    codes=a['src'][ix];counts=coherent(ok)
    # Additional camera support for isolated surface controls; no such exception for missing cells.
    ref=(codes==1)&ok
    checks={}
    for key,filt in [('strong_pair',ref),('multiple',ref&(sw['second']>.74))]:
        checks[key]=dict(n=int(filt.sum()),err=quant(abs(z[filt]-a['h'][ix][filt])))
    selected=ok&(codes==0)&(counts>=4)&(W['w'][ix]==0)&~W['un'][ix]
    selected&=(abs(z-a['dtm'][ix])<1.3)&(abs(g)<1.45)
    selected&=~np.isfinite(a['cap'][ix])|(z<=a['cap'][ix]+.22)
    seed=np.zeros_like(a['h'],bool);seed[j[selected],i[selected]]=True
    seed=keep(seed,7)
    val=np.full_like(a['h'],np.nan);val[ix]=z;val[~seed]=np.nan
    # Class from the agreeing registered pair only. Suppress isolated surface noise.
    r,g,b=col.T
    cls=np.where((g>=r*.995)&(g>b*1.10)&(g-b>5),4,np.where((r>g*1.05)&(r>b*1.19)&(r-g>5),5,2))
    label=np.zeros_like(a['cls']);label[ix]=cls;label[~seed]=0
    if seed.any():label[seed]=ndi.median_filter(extend(label,seed),3)[seed]
    return val,label,checks

def run(s):
    out=target(s);origin=baseline(s);g,p,a=inputs(s)
    for path in ['grid.npz','plane.npz','depth.npz','domain.json','evidence.json','evidence.npz','test.json']:
        if not (out/path).exists():shutil.copy2(origin/path,out/path)
        assert sha(out/path)==sha(origin/path)
    w=np.load(out/'water.npz');raw=np.load(origin/'land.npz')
    added=(w['w']>0)&(a['w']==0);wet=w['w']>0
    # Water replaces a conflicting label before either view is assembled; keep the full previous arrays.
    changes={str(k):int((added&(a['src']==k)).sum()) for k in range(5)}
    a.update(w=w['w'],level=w['level'],ambig=w['un'])
    a['src'][added]=0;a['cls'][added]=6;a['h'][added]=np.nan
    assert not (wet&(a['src']>0)).any()
    oldinf=(a['src']==2)
    gate=load(out/'road_results.json')['gates']
    if not gate['5']:a['src'][oldinf]=4
    prior=a['src']>0
    hole=~prior&~wet&~a['ambig']
    built=np.load(out/'built.npy')
    assert not (wet&built).any()
    e=p['e'];h=a['h']
    stereo_h,stereo_cls,diagnostics=stereo(s,a,p,w)
    seed=np.isfinite(stereo_h)&hole&~built
    # Reject every newly detached supplied patch. Its measurements remain in gap_sweep.
    attached=ndi.binary_propagation(prior|wet,mask=prior|seed|wet)
    floating=seed&~attached;seed&=attached
    valid=seed|prior
    # Respect the original observation area. Outside it only retain directly matched stereo cells.
    # No interpolation out across an exterior edge, basin or unknown shore.
    distance=ndi.distance_transform_edt(~valid)*.5
    base=e&hole&~seed
    views=p['v'][:,:,0]
    under=ndi.binary_dilation(built,disk(2))
    near_mask=(distance<=3.5)&(a['dist']<=12.)&(views>=2)
    around_foot=(distance<=7.5)&under&(views>=2)
    interior=ndi.binary_fill_holes(valid)&(distance<=8.)
    gap=base&(near_mask|around_foot|interior)
    obstacle=ndi.binary_dilation(wet|a['ambig'],disk(1))
    gap&=~obstacle
    h[seed]=stereo_h[seed]
    repair=constrained(h,gap|valid,p['grade'],a['cap'])
    take=np.isfinite(repair)&gap
    h[take]=repair[take]
    a['src'][seed|take]=4
    a['cls'][seed]=stereo_cls[seed]
    a['cls'][take]=extend(a['cls'],valid)[take]
    # Only regularize temporary classifications, leaving the previous observed classes untouched.
    cls=a['cls'];ph=a['src']==4
    counts=np.stack([ndi.gaussian_filter(((a['src']>0)&(cls==k)).astype('f'),1.15) for k in [2,4,5]])
    dominant=(counts.max(0)>counts.sum(0)*.66)&ph&(cls!=0)
    agree=np.array([2,4,5])[counts.argmax(0)]
    recolor=dominant&(agree!=cls);cls[dominant]=agree[dominant]
    a['dtm']=extend(h)
    fixed=(raw['src']>0)&~added
    assert np.array_equal(h[fixed],raw['h'][fixed])
    assert np.isfinite(h).sum()==(a['src']>0).sum()
    assert np.all((a['src']>0)==np.isfinite(h))
    assert not (wet&(a['src']>0)).any()
    assert np.allclose(raw['h'][raw['src']==1],a['a'][raw['src']==1])
    new=seed|take;holes=np.count_nonzero(e&~((a['src']>0)|wet))
    stats=dict(previous_terrain_water_conflicts=changes,demoted=int((oldinf&(a['src']==4)).sum()),
        retained_e_sha=hashlib.sha256(e.tobytes()).hexdigest(),detached=int(floating.sum()),match=int(seed.sum()),match_in_e=int((seed&e).sum()),interp=int(take.sum()),
        under=int((take&built).sum()),open_e=int(holes),recolor=int(recolor.sum()),controls=diagnostics,
        max_change_m=0,ground=np.bincount(a['src'].ravel(),minlength=5),water=np.bincount(a['w'].ravel(),minlength=5))
    assert stats['retained_e_sha']==load(origin/'domain.json')['e_sha']
    save(out/'surface_changes.json',stats)
    np.savez_compressed(out/'land.precolor.npz',**a)
    np.savez_compressed(out/'source_delta.npz',stereo=seed,interpolated=take,wet=added,lower_confidence=oldinf&(a['src']==4),label_update=recolor)
    color=np.array([[235,239,241],[220,60,60],[120,120,125],[40,140,60],[110,200,110],[150,120,80],[60,110,200]])[a['cls']]
    delta=color.copy()*.5+68;delta[seed]=[0,219,225];delta[take]=[217,91,133];delta[added]=[42,124,240]
    img(out/'surface_check.png',np.concatenate([color,delta],1))
    print(s,changes,'seeds',seed.sum(),'E',np.sum(e&seed),'interp',take.sum(),'open E',holes,'ctrl',diagnostics,flush=True)
    trees=load(origin/'trees.json');top=corners(a)
    for q in trees:
        pt=np.array(q['center'])
        ij=tuple(np.floor(pt*2).astype('i')[::-1])
        if built[ij] or wet[ij]:
            q.update(status='candidate',review='obstacle at ground centre')
            continue
        if a['src'][ij]==0:continue
        val=float(contact(top,pt[None])[0])
        if val<q['top']-.65:
            q['bottom']=val;q['lower']=max(q['lower'],val+.1)
    save(out/'trees.json',trees)
if __name__=='__main__':
    for s in get_sites():run(s)
