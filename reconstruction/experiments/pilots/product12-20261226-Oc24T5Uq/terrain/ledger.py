"""Separate ray-height difference, sensor-coordinate overburden and free-space evidence."""
from sources import *
from sampler import Terrain
from constraints import returned
from clearscan import free
import sys
labels=[
 'no_peer_support','endpoint_outside_xy','beyond_elevation_envelope','at_or_below_water',
 'sloping_or_offset_footprint','shallow_vertical_gap','nearby_dense_lower_return',
 'higher_measured_terrain','ambiguous_lower_layer']
def ledger(site,previous='clear4',variant='v4safe',save=True):
    a=scene(site);t=Terrain(site,O/'out' if variant=='deployed' else O/variant/'out')
    ref=P/'qa'/previous/site;src={}
    q=load(bind(src,ref/'results.json'));assert q['mesh']==t.version
    u=np.load(bind(src,ref/'hits.npz'));eq=np.load(bind(src,ref/'support_exact.npz'))
    pair=np.load(bind(src,P/{'clear4g':'qa/paired4g','clear4h':'qa/paired4h'}.get(previous,'qa/paired04')/(site+'.npz')))
    idx=np.searchsorted(pair['ray_index'],u['index'])
    assert np.array_equal(pair['ray_index'][idx],u['index'])
    view=pair['other'][idx];end=u['endpoint'].astype(float);loc=u['location']
    k=(u['source']!=0)&(u['material']!=MAT.index('water'))
    selected=k&(eq['strong']|eq['asset'])
    # Keep all rows and the native direction test. A separate 5 deg direction
    # corroborates registration, not the physical interpretation of water or glass.
    peer=view[:,3]>0;tgt=t.query(end[:,:2]);h=tgt['z'];delta=h-end[:,2]
    relief=loc[:,2]-h;step=loc[:,2]-end[:,2];dx=np.linalg.norm(loc[:,:2]-end[:,:2],axis=1)
    assert np.allclose(step,u['z_gap'])
    v=np.isfinite(h);c,r=np.floor((end[:,:2]-t.origin)/t.step).astype(int).T
    r=r.clip(0,t.shape[0]-1);c=c.clip(0,t.shape[1]-1)
    wet=t.mat==MAT.index('water')
    if wet.any():
        depth,nn=nd.distance_transform_edt(~wet,return_indices=True);d=depth[r,c]*t.step
        level=t.z[nn[0,r,c],nn[1,r,c],0]
    else:d=np.full(len(r),np.inf);level=np.full(len(r),-np.inf)
    risk=(tgt['mat']=='water')|((d<=5)&(end[:,2]<(level-.2)))
    original=returned(site,a,src)
    def native(coords):
        cc,rr=np.floor((coords[:,:2]-a.xy)*2).astype(int).T
        inside=(rr>=0)&(rr<a.shape[0])&(cc>=0)&(cc<a.shape[1])
        return inside,rr.clip(0,a.shape[0]-1),cc.clip(0,a.shape[1]-1)
    orig_end,ry,cx=native(end);orig_hit,_,_=native(loc)
    # Replay the original clamped pre-extension lookup for old records only.
    # Outside endpoints are screened before layer tests and cannot be selected.
    dense=np.where(orig_end,original[ry,cx],np.nan) if previous in ("clear4g","clear4h") else original[r,c]
    close=abs(dense-end[:,2])<=.35
    high=((end[:,2]<t.z.min()-.5)|(end[:,2]>t.z.max()+2))
    flag=np.full(len(r),8,'u1')
    for why,mask in reversed(list(enumerate([~peer,~v,high,risk,delta<=.25,delta<=2.,close,tgt['evidence']=='observed']))):flag[mask]=why
    def summarize(mask):
        vals=dict(n=int(mask.sum()),peer=int((mask&peer).sum()),offmap=int((mask&peer&~v).sum()),
                  joint_gt_2m=int((mask&peer&(step>2.)&(delta>2.)).sum()),greater_2m_hit=int((mask&peer&(step>2.)).sum()),
                  footprint_gt_2m=int((mask&peer&(delta>2.)).sum()),credible_low_dense_gt2m=int((mask&(flag==6)).sum()),
                  same_xy_25cm_or_less=int((mask&peer&(delta<=.25)).sum()),at_or_below_water=int((mask&peer&risk&v).sum()),
                  dry_votes={j:int((mask&(flag==i)).sum())for i,j in enumerate(labels)})
        assert sum(vals['dry_votes'].values())==vals['n'];return vals
    audit=dict(known_frames=q['frames'],site=site,inputs=src,variant=variant,mesh=t.version,hit_rows=len(r),
        original_xy_screened=summarize(selected&orig_hit),extension_screened=summarize(selected&~orig_hit),
        all_screened=summarize(selected),strong=summarize(k&eq['strong']),asset=summarize(k&eq['asset']),known_footprint=summarize(k&(u['type']>0)),
        high_rays=summarize(selected&(step>2)),deep_target=summarize(selected&(delta>2)),
        repeated_or_strong=summarize(k&(u['confirmed']|eq['strong'])),raw_nonwater=summarize(k))
    if save:
        folder=QA/'paired'/previous;folder.mkdir(exist_ok=True,parents=True)
        dump(folder/(site+'.json'),audit)
        np.savez_compressed(folder/(site+'.npz'),ray_id=u['index'],source=u['source'],material=u['material'],strong=eq['strong'],
            asset=eq['asset'],endpoint=end,hit=loc,**(dict(original_end=orig_end,original_hit=orig_hit) if previous in ("clear4g","clear4h") else {}),hit_minus_endpoint=step,ground_minus_endpoint=delta,
            z_change_between_hit_and_endpoint=relief,horizontal_distance=dx,water_distance=d,nearest_level=level,
            dense_layer=dense,peer=view[:,3],ten_cm=view[:,6],flag=flag,selected=selected)
    v=audit['all_screened'];y=audit['high_rays']
    print(previous,site,v['n'],v['peer'],v['greater_2m_hit'],v['footprint_gt_2m'],v['credible_low_dense_gt2m'],y['joint_gt_2m'],y['dry_votes'],flush=True)
    return audit
if __name__=='__main__':
    folder,variant=sys.argv[1:3]
    for site in sys.argv[3:]or os.environ['SITES'].split():
        if (P/'qa'/folder/site/'support_exact.npz').is_file():ledger(site,folder,variant)
