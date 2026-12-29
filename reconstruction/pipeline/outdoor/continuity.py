"""Experimental alternative for rolling terrain. Only measured continuous paths may be restored.
The previous anchor set is immutable. Geometry, not greenness, determines path continuity.
No assumption that an observed vegetated surface is bare earth.
"""
from builders import *
import builders
from scene_pipeline import water_survey


def flood(z,seed,can,step=.255,rounds=112):
    # Trigger only through directly adjacent measured cells with a bounded step and local gradient.
    reach=seed.copy();view=can&~seed
    require(reach.shape==view.shape==z.shape,'flood shape')
    active=view|seed
    if not active.any():return reach
    y,x=np.where(active)
    sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    v=z[sl];in0=reach[sl];valid=view[sl]
    xlink=(abs(v[:,1:]-v[:,:-1])<step)
    ylink=(abs(v[1:]-v[:-1])<step)
    for i in range(rounds):
        new=np.zeros_like(in0)
        new[:,1:]|=in0[:,:-1]&xlink;new[:,:-1]|=in0[:,1:]&xlink
        new[1:]|=in0[:-1]&ylink;new[:-1]|=in0[1:]&ylink
        new&=valid&~in0
        if not new.any():break
        in0|=new
    return reach
def grow_valid(anc,veg,d,p,water):
    old=np.isfinite(anc);z=p['z'];good=p['good']
    f,num,cnt,agree=d['f'],d['num'],d['cnt'],d['agree']
    mat=np.maximum(d['vote'],d['aux']/255.)
    tree=mat[:,:,2];green=mat[:,:,3];road=mat[:,:,1];soil=mat[:,:,4]
    colored=d['rgb'].astype('f');r,g,b=colored.transpose(2,0,1)
    leaf=(tree>.17)|(green>.30)|((g>.95*r)&(g>b*1.1)&(g>b+5))
    direct=(num>=7)&(cnt>=3)&(agree>=3)
    low_spread=(f[2]-f[0]<.245)&(abs(f[1]-d['mid'])<.31)
    allowed=(~water)&good&(mat[:,:,0]<.42)&(mat[:,:,6]<.30)&(mat[:,:,5]<.33)
    smooth=direct&allowed&low_spread
    # Flat roofs are not candidates across a vertical jump. Isolated inconsistent cells cannot bridge a path.
    hits=np.zeros_like(good,'u1');opposites=np.zeros_like(hits)
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        v0=np.roll(z,(dy,dx),axis=(0,1));v1=np.roll(z,(-dy,-dx),axis=(0,1))
        agree0=np.roll(good,(dy,dx),axis=(0,1))&(abs(v0-z)<.26*np.hypot(dy,dx))
        agree1=np.roll(good,(-dy,-dx),axis=(0,1))&(abs(v1-z)<.26*np.hypot(dy,dx))
        hits+=agree0;hits+=agree1
        opposites+=agree0&agree1&(abs(.5*(v0+v1)-z)<.09)
    ground=leaf|((road>.48)|(soil>.45))
    can=smooth&(hits>=5)&(opposites>=2)&ground
    can[[0,-1]]=False;can[:,[0,-1]]=False
    seed=old&good&~water&(hits>=4)&(opposites>=1)
    reach=flood(z,seed,can)
    change=(reach&can)&~old
    new=anc.copy();new[change]=z[change]
    plant=veg|(change&leaf)
    require(np.array_equal(new[old],anc[old]) and not np.any(plant&~np.isfinite(new)),'new observations changed prior evidence')
    require(not (change&water).any(),'crossed water')
    return new,plant,dict(new_anchors=change.sum(),vegetated=(change&leaf).sum(),previous=old.sum(),direct=int(smooth.sum()),seeds=seed.sum(),eligible=can.sum(),spread=stats((f[2]-f[0])[change]))


def _screen_support(d, p, wet, masks):
    """Keep both measured supports from the same grade and elevation plane.

    Releasing a wet patch changes the input to the local roughness filter.
    Even a dry neighbour can lose support. Replay the initial exclusion
    before growing the active terrain. Never recover a display height.
    """
    current, cover = terrain.measure(d, p, wet)
    if 'disputed' not in masks:
        return current, cover, 0
    disputed = masks['disputed']
    retained = masks['w'] > 0
    require(disputed.dtype == bool and disputed.shape == wet.shape
            and not (disputed & retained).any()
            and np.array_equal(wet, retained | masks['un'])
            and 'initial_body' in masks
            and np.array_equal(masks['initial_body'] > 0, retained | disputed),
            'screened terrain exclusion')
    if not (disputed & ~wet).any():
        return current, cover, 0
    previous, vegetation = terrain.measure(d, p, wet | disputed)
    # A point previously reached by continuity may now pass the
    # roughness filter directly. Its measured vegetation class comes
    # from that path. Never promote the previous path to new seeds:
    # that would compound the travel budget on successive screens.
    competing = np.isfinite(current) & ~np.isfinite(previous) & ~disputed
    if competing.any():
        grown, prior_cover, _ = grow_valid(previous, vegetation, d, p, wet | disputed)
        overlap = competing & np.isfinite(grown)
        cover[overlap] = prior_cover[overlap]
    restored = np.isfinite(previous) & ~np.isfinite(current)
    current[restored] = previous[restored]
    cover[restored] = vegetation[restored]
    return current, cover, int(restored.sum())


def updated(q,out):
    S=builders.scope(q,out)
    if out.name=='assembly':
        def measure(d,p,wet):
            old, veg, recovered = _screen_support(d, p, wet, arrays(out/'water.npz'))
            a,v,info=grow_valid(old,veg,d,p,wet)
            info['restored_anchors'] = recovered
            save(out/'continuity.json',info);log('measured continuity',info)
            return a,v
        S.terrain=clone(terrain,rect=lambda s:q.bounds,folder=lambda s:out,measure=measure,
                        legacy_evidence=water_survey.reject_legacy_evidence,sites=(q.key,))
    return S
def development(root,newroot):
    water_survey.check_evidence(root)
    water_survey.check_evidence(newroot)
    require(root!=newroot and not (newroot/'freeze.json').exists() and not (newroot/'evaluation').exists(),'protected development copy')
    require((root/'assembly/qa.json').exists(),'run original version first')
    src=load(root/'source.json')
    require(fingerprint(src['files'])==src['digest'],'foreign source')
    paths=['source.json','alignment.json','matches.db','dense_plan.json','depth.json','fusion.json','undistorted.json','semantic.json','models.json','matches.json','features.json','mvs','photos','sparse','metric','masks','geometry','map']
    for item in paths:
        dest=newroot/item
        if not dest.is_symlink():
            require(not dest.exists(),'nonempty development copy')
            dest.symlink_to(root/item)
        require(dest.resolve()==(root/item).resolve(),'mixed upstream sources')
    plan=dict(parent=str(root),source=src['digest'],baseline=sha(root/'assembly/Scene.blend'),code=sha(__file__),purpose='development alternative after the external pilot. Shares the same primary views.')
    if (newroot/'variant.json').is_file():require(load(newroot/'variant.json')==plan,'use another run name')
    else:save(newroot/'variant.json',plan)
    q=Scene(newroot,check=False)
    out = builders.build(q, scope_fn=updated)
    builders.geometry(q, out)
    comp=arrays(root/'assembly/land.npz');now=arrays(out/'land.npz')
    old=np.isin(comp['src'],[1,3])
    added=~old&np.isin(now['src'],[1,3])
    require(np.array_equal(now['src'][old],comp['src'][old]) and np.array_equal(now['h'][old],comp['h'][old]),'moved old observations')
    require(np.array_equal(comp['w'],now['w']) and np.array_equal(comp['level'],now['level'],equal_nan=True),'shoreline changed')
    out1=load(out/'continuity.json')
    out1.update(new_confirmed=int(added.sum()),new_heights=stats(abs(comp['h'][added]-now['h'][added])),base=load(root/'assembly/coarse.json')['visible'],active=load(out/'coarse.json')['visible'])
    save(out/'delta.json',out1);log('comparison',out1)
if __name__=='__main__':
    # Bind the same function object that builders checks on a screened map.
    import continuity as module
    s,baseline,name=sys.argv[1:]
    root=path_for(s,baseline);variant=path_for(s,name)
    with exclusive(variant,'development'):
        module.development(root,variant)
