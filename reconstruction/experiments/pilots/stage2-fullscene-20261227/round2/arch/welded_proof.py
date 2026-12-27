"""Locate existing multi-view skylight relief without adding a coincident shell."""
from arch import *

def proof(root,site):
    path=root/site;patch=load(path/'patch.json');rows=[]
    eligible={r['id']:r for r in patch['assignments'] if r['material']=='glass'}
    if not eligible:return rows
    cs,obs=reopen(site,ROOT/'samples');cams=load(path/'modeling_cameras.json')
    for b in buildings(site):
        if b.id not in eligible:continue
        sel=set(eligible[b.id]['faces']);gs=[g for g in b.groups if g.role in ('roof','skylight','arch') and set(g.faces)<=sel]
        if not gs:continue
        ids=np.concatenate([g.faces for g in gs]);v=b.v[np.unique(b.f[ids])];cloud=b.tri[ids].mean(1);mid=np.average(cloud,axis=0,weights=b.area[ids])
        support=Counter();residual=[];signed=[]
        for g in gs:
            p,ii,d=obs(b,g);ok=np.abs(d['dz'])<=.35
            for j,k in enumerate(ii):
                mask=ok[j]&(ok.sum(0)>=2)
                if not mask.any():continue
                raw=d['dz'][j,mask];support[k]+=int(mask.sum());residual.extend(abs(raw))
                signed.extend((unproject_hit(cs[k],p.xyz[mask],raw)-p.xyz[mask])@g.n)
        cameras=[k for k,count in support.most_common() if count>=8]
        views,sep=viewproof(cs,cameras,mid)
        for r in views:
            c=cams[str(r['seq'])];r.update(c,sample_hits=support[r['seq']])
            for q in b.row['views']:
                if q['camera_seq']==r['seq']:r.update(crop=str(B/q['crop']),crop_sha256=q['crop_sha256'])
        prior=B/'materials_v2'/site/(b.id+'-assignment.jpg')
        rows.append(dict(site=site,id=b.id,material='glass',source='inferred',geometry='welded original, no duplicate',
            faces=sorted(ids.tolist()),area_m2=round(float(b.area[ids].sum()),5),source_groups=[g.key for g in gs],
            centre_m=mid.tolist(),bounds_m=[v.min(0).tolist(),v.max(0).tolist()],delta_z_m=round(float(np.ptp(v[:,2])),5),
            sampled_depth_hits=len(residual),p50_abs_z_m=round(float(np.median(residual)),5),
            p50_signed_normal_m=round(float(np.median(signed)),5),sample_gate='same samples with >=2 depth hits inside 0.35 m, not holdout accuracy',
            views=views,max_angle_at_centre=sep,first_round_jpg=str(prior) if prior.exists() else None,
            first_round_jpg_sha256=sha(prior) if prior.exists() else None))
    return rows

if __name__=='__main__':
    folder=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'out')
    records=[r for site in sites for r in proof(folder,site)]
    save(ROOT/'welded_skylights.json',records)
    for r in records:print(r['site'],r['id'],len(r['faces']),r['area_m2'],r['delta_z_m'],r['sampled_depth_hits'],r['p50_signed_normal_m'],[v['camera'] for v in r['views'][:4]])
