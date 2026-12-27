"""Re-read serialized terrain. Test the whole raster domain including every welded side."""
from sources import *
from exchange import read
from mesh import verify,topology
from add_border import materialized,extend
from sampler import Terrain
from collections import Counter
import sys
def test_fixture():
    z=np.asarray([[0,0,2,2],[0,0,2,2],[0,0,1,1],[0,0,1,1]],'f')
    X=np.repeat(z[...,None],4,axis=-1);X=extend(X,[2,2,0,0])
    assert np.array_equal(X[2:,2:,0],z)
    wet=X[...,0]==0
    mat=np.where(wet,MAT.index('water'),MAT.index('stone')).astype('u1')
    h=X[...,0];s=np.zeros_like(mat)
    # One step to exercise the two-level representation without colliding three levels.
    h[h==1]=2;X[:]=h[...,None]
    v,f,m,e,g,C,E=topology(h,wet,s,mat,s,np.array([-1.,-1.]),materialized(X))
    assert np.array_equal(C,X)
    assert verify(v,f,[-1,-1,2,2],2*h.size)['riser_faces']>0
    assert (e[2*h.size:]!=0).all()
    for damaged in [f[:-1],np.vstack([f,f[0]]),np.r_[f[:1,::-1],f[1:]]]:
        try:verify(v,damaged,[-1,-1,2,2],2*h.size)
        except AssertionError:continue
        raise AssertionError('missed open, duplicate or flipped triangle')
    return 'joined water step, exterior continuation, rejected one missing side, duplicate and flipped triangle'
def scene_report(s,version):
    path=O/version/'out'/s/'Terrain.npz'
    p=read(path,coded=True);t=Terrain(s,O/version/'out')
    assert p['site']==s and p['kind']=='terrain' and sha(path)==t.version
    assert np.array_equal(p['transform'],np.eye(4))
    v=p['v'];f=p['f'];ev=p['evidence'];g=p['groups'];m=p['mat']
    assert v.shape[1]==3 and f.shape[1]==3 and f.min()==0 and f.max()==len(v)-1
    H,W=t.shape;n=2*H*W
    assert np.isfinite(v).all()
    assert np.all((m>=0)&(m<len(MAT))) and np.all((ev>=0)&(ev<len(EV)))
    assert set(map(str,np.unique(g)))<=set(p['meta']['group_names'])
    q=verify(v,f,t.bounds,n)
    assert all(q[k]==p['meta']['topology'][k]for k in q)
    for a,b in [(ev,t.ev),(m,t.mat),(g,t.group)]:
        assert np.array_equal(a[:n:2],b.ravel())and np.array_equal(a[1:n:2],b.ravel())
    # Every original vertex height, every projected edge orientation, no zero-area riser.
    z=t.z.reshape(-1,4)
    for k in range(0,n,200000):
        stop=min(k+200000,n)
        pts=v[f[k:stop]]
        tri=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
        assert np.all(tri[:,2]==.25)
        c=z[k//2:stop//2]
        assert np.array_equal(pts[::2,:,2],c[:,[0,1,2]]) and np.array_equal(pts[1::2,:,2],c[:,[0,2,3]])
        cell=np.arange(k//2,stop//2)
        xy=t.origin+np.c_[cell%W,cell//W]*.5
        assert np.array_equal(pts[::2,0,:2],xy)
        assert np.array_equal(pts[::2,1,:2],xy+[.5,0]) and np.array_equal(pts[::2,2,:2],xy+.5)
        assert np.array_equal(pts[1::2,0,:2],xy) and np.array_equal(pts[1::2,1,:2],xy+.5) and np.array_equal(pts[1::2,2,:2],xy+[0,.5])
    side=v[f[n:]];norm=np.cross(side[:,1]-side[:,0],side[:,2]-side[:,0])
    assert np.all(norm[:,2]==0) and np.all((norm[:,:2]!=0).any(1))
    gen=np.random.default_rng(20261226)
    i=gen.integers(0,n,2048);weights=gen.dirichlet([2,2,2],len(i))
    probes=(v[f[i]]*weights[:,:,None]).sum(1)
    err=float(np.max(abs(probes[:,2]-t(probes[:,:2]))));assert err<1e-8
    out=t.query(t.origin-.01);assert np.isnan(out['z'])and out['group']==-1 and out['mat']=='unknown'
    # Original region and padding are deliberately counted separately.
    old=Terrain(s);pre=Terrain(s,O/'v4g/out')
    left,bottom=np.rint((old.origin-t.origin)*2).astype('i')
    sl=np.s_[bottom:bottom+old.shape[0],left:left+old.shape[1]]
    patch=(t.z[sl]!=pre.z).any(-1)
    assert not np.any(patch&((pre.ev==0)|(pre.group==3)|(pre.mat==MAT.index('water'))))
    assert np.array_equal(t.ev[sl],pre.ev)and np.array_equal(t.mat[sl],pre.mat)
    if version=='border4g':assert not patch.any()
    else:assert patch.sum()*.25==load(O/'final4h/qa/manifest.json')[s]['dry_original_changed_m2']
    fixed=(old.mat==MAT.index('water'))|(old.group==3)
    assert np.array_equal(old.z[fixed],t.z[sl][fixed])
    ext=np.ones(t.shape,bool);ext[sl]=False
    assert np.array_equal(ext,t.group==13) and np.all(ev[g==13]==EV.index('placeholder'))
    spts=load(P/'objects/stage/qa'/(s+'_cars.json'))['cars']
    xy=np.asarray([w[:2]for x in spts.values()for w in x['contacts']]).reshape(-1,2)
    assert np.isfinite(t(xy)).all()
    delta=float(np.max(abs(t(xy)-old(xy)),initial=0.))
    # Water validation does not silently treat extension placeholders as ground truth.
    wet=t.mat==MAT.index('water');wu=wet&~ext;L,nb=nd.label(wet);_,nc=nd.label(wu)
    assert np.all(np.ptp(t.z[wet],axis=1)==0)
    for dy,dx in [(0,1),(1,0)]:
        a,b=np.s_[dy:,dx:],np.s_[:H-dy,:W-dx];w=wet[a]&wet[b]
        assert np.array_equal(t.z[a][w,0],t.z[b][w,0])
    assert nc==load(QA/'cross'/(s+'.json'))['components']
    co=lambda keys,arr:{k:int(x)for k,x in zip(keys,np.bincount(arr,minlength=len(keys)))}
    stats=dict(site=s,sha=t.version,topology=q,materials=co(MAT,m),evidence=co(EV,ev),original_evidence=co(EV,ev[g!=13]),
        original_area_m2=old.z.shape[0]*old.z.shape[1]*.25,extra_m2=ext.sum()*.25,extra_faces=(g==13).sum(),extra_risers=(g[n:]==13).sum(),
        original_patch_m2=patch.sum()*.25,wet_components=nb,original_wet_components=nc,original_water_m2=wu.sum()*.25,
        extra_water_m2=(wet&ext).sum()*.25,distinct_water_levels=len(np.unique(t.z[wu,0])),vehicle_points=len(xy),
        maximum_support_z_shift_from_v3_m=delta,interior_queries=len(i),max_z_replay_error_m=err)
    if s=='reservoir':
        a=np.load(QA/'cross/dam.npz');q=load(QA/'cross/dam.json')
        h=t(a['station'],'low');knots=t(np.c_[a['knots_x'],a['knots_y']],'low')
        assert np.ptp(t.z[wu])==0
        level=float(t.z[wu][0,0]);assert level==q['water_level_m']
        free=h-level;crest=knots-level
        assert np.isfinite(free).all()and np.isfinite(crest).all()
        stats['dam']=dict(level_m=level,stations=len(h),direct=int(np.sum(t.query(a['station'],'low')['evidence']=='observed')),
            submerged=int(np.sum(free<=0)),below_30cm=int(np.sum(free<.3)),groups=int(len(h)//10),submerged_groups=int(np.sum(np.min(free.reshape(-1,10),axis=1)<=0)),
            station_min_m=float(free.min()),knots=len(knots),knots_min_m=float(crest.min()),max_change_from_v3_m=float(np.max(abs(free-a['delta']))),
            initial_columns_with_placeholder_bank=int((a['placeholder_m']>0).sum()),independent_water_level=False)
    if s=='village_farm':
        a=np.load(QA/'cross/bridge.npz');xy=a['xy'][a['inner']];height=t(xy)
        cc,rr=np.floor((xy-t.origin)*2).astype(int).transpose(2,0,1);ids=np.unique(L[rr,cc])
        gap=a['under'][a['inner']]-height
        stats['bridge']=dict(wet=int(np.sum(t.query(xy)['mat']=='water')),total=height.size,connected=bool(len(ids)==1 and ids[0]>0),deck_prior_min_gap_m=float(gap.min()),solid_check_elsewhere=True)
    if s=='a_full':
        groups=load(QA/'a_full.json')['artificial_paving']
        stats['paving']=dict(candidates=len(groups),raw_cells=sum(q['pixels']for q in groups),raw_wet=sum(q['old_water']for q in groups),group4_cells=int((t.group==4).sum()),plastic_cells=int((t.mat==MAT.index('plastic')).sum()))
    print(s,t.version[:10],q.get('faces',len(f)),err,delta,stats['extra_m2'],flush=True)
    return stats
def run(version):
    out=dict(version=version,synthetic=test_fixture())
    data=out['sites']={s:scene_report(s,version)for s in os.environ['SITES'].split()}
    def sumkeys(k):return {j:sum(q[k][j]for q in data.values())for j in next(iter(data.values()))[k]}
    out['total']={k:sum(x[k]for x in data.values())for k in ['original_area_m2','extra_m2','extra_faces','extra_risers','original_patch_m2','wet_components','original_wet_components','original_water_m2','extra_water_m2','vehicle_points','interior_queries']}
    for k in ['materials','evidence','original_evidence','topology']:out['total'][k]=sumkeys(k)
    out['total']['max_z_replay_error_m']=max(q['max_z_replay_error_m']for q in data.values())
    H=QA/('final_height4h' if version=='final4h' else 'final_height')
    cases=[v for v in load(H/'hard.json')if v['site']!='pooled']
    assert len(cases)==len(data)*2
    out['hard']=dict(tests=len(cases),conditioned=sum(v['conditioned_pass']for v in cases),harmonic=sum(v['harmonic_pass']for v in cases),summary=sha(H/'summary.json'))
    fn='geometry4h.json' if version=='final4h' else 'final.json';dump(QA/fn,out)
    print(fn,out['hard'],flush=True)
if __name__=='__main__':
    variant=sys.argv[1] if len(sys.argv)>1 else 'border4g'
    assert variant in ('border4g','final4h');run(variant)
