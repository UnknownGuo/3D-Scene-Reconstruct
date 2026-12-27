"""Produce exactly one empty-target stage 2 terrain, gates run on readback."""
from ground import (prepare,sha,load,require,inputs,HERE,PRIOR,P,EV,MAT,Path,os,sys,np,json,read,
                    specks,edges)
import geometry as gg
from rays_gate import compare,contact,cast
from rtmodel import digest
import resource,time

def save(path,obj):
    with path.open('x') as stream:json.dump(obj,stream,allow_nan=False,ensure_ascii=False,indent=2,sort_keys=True);stream.write('\n')

def ray_gate(site,parent,audit):
    base=HERE/'reference_rays';d=parent/site
    final,doc=cast(site,parent,parent/'rays')
    (parent/'rays'/site).rename(d/'rays')
    ledger={};ok=True
    for name,h in (('frozen',audit['source_sha256']),('round1',audit['measure']['prior_sha256']),('round2',audit['candidate_sha256'])):
        a,r=(final,doc) if name=='round2' else contact(base/name/site)
        require(r['mesh']==h and r['observations']==doc['observations'] and r['script']==doc['script'] and
                r['total']==doc['total'],'mismatched ray kernel, roster or terrain')
        ok&=compare(a,final) and all(final[k]['inferred_dual']<=a[k]['inferred_dual'] for k in a)
        ledger[name]={**a,'background':r['candidates']['background']}
    return dict(no_new_early=bool(ok),comparisons=ledger,ray_roster_sha256=doc['observations'],
        kernel_sha256=doc['script'],total=doc['total'],backend='Mitsuba llvm_ad_rgb / CPU',
        scope='Full registered rays. Paired non-regression: wheel and wall_foot. Background hits are diagnostics, not new sight votes.')

def precheck(a,m):
    require(a['internal_open_edges']==0 and a['non_manifold_edges']==0 and a['euler']==1,'surface incidence')
    require(a['height_only_delta_bound_m']<=.025 and a['risers']['lost']==0 and a['risers']['height_changes']==0,'height protection')
    require(a['faces_after']<m['prior_triangles'],'no reduction')
    for key in ('road','green','shoreline'):
        r=m['curves']['round2'][key];previous=m['curves']['round1'][key]
        if previous['segments']:
            require(r['segments']>0 and r['corners_ge75']<=previous['corners_ge75'],('edge turn regression',key))
    rough=m['roughness'];a1,a2=rough['round1'],rough['round2']
    require(a2['mean']<a1['mean'] and a2['bend_ge15']<=a1['bend_ge15'] and a2['bend_ge30']==0,('roughness regression',rough))

def build(site,root):
    root=Path(root).resolve();require(HERE in root.parents and site in os.environ['SITES'].split(),'unauthorized destination')
    require(root.is_dir(),'no run root');pending=root/'.pending';d=pending/site
    if (root/site).exists() or d.exists():raise FileExistsError(site)
    require(not pending.is_symlink(),'untrusted staging');d.mkdir(parents=True)
    out,a,review,head,md=prepare(site)
    # Vector diagnostics also retain the old index convention for consumers.
    for key,id in [('water_edges',MAT.index('water')),('road_edges',MAT.index('asphalt'))]:
        segments=edges(review['after']==id);w=review['after'].shape[1]+1
        review[key]=np.stack((segments//w,segments%w),axis=-1)
    review['small_dry_components']=specks(review['after'])[0]
    file=d/'Terrain.npz'
    np.savez(file,header=json.dumps(head,ensure_ascii=False),**out);a['candidate_sha256']=sha(file)
    save(d/'ready.json',dict(sha256=a['candidate_sha256'],role='mesh binding; see audit.json for verdict'))
    payload=read(file,True)
    require(all(np.array_equal(payload[k],v) for k,v in out.items()),'readback failure');del out
    s=gg.Sheet(payload['v'],payload['f']);a.update(gg.topology(s.v,s.f))
    a['water']=gg.hydrology(site,s,payload,review,a)
    a['measure'],detail=gg.metrics(site,s,payload,review,a)
    a['support'],rows=gg.support(site,s,payload,md)
    a['smooth_mean_laplacian_before_m']=a['measure']['roughness']['frozen']['mean']
    a['smooth_mean_laplacian_after_m']=a['measure']['roughness']['round2']['mean']
    a['height_bound_scope']='Maximum over common XY-refaired triangulation overlay; Eulerian fixed-centre displacements in measure.abs_dz_at_same_xy_m.'
    a['xy_protection']='1 m original buffer retained on all ground-contact objects; airborne crowns checked by whole triangles and restored on 2–3m violation. Original contact targets and dam fixed. All vertical risers share XY and preserve Z.'
    a['topology_f32']=dict(xyz_sha256=digest(s.v),tri_sha256=digest(s.f),flips=0)
    a['evidence_counts']={ev:int(np.count_nonzero(payload['evidence']==i)) for i,ev in enumerate(EV)}
    a['material_counts']={mat:int(np.count_nonzero(payload['mat']==i)) for i,mat in enumerate(MAT)}
    a['source_hashes']={n:sha(HERE/n) for n in ('ground.py','curve.cpp','curve.so','geometry.py','rays_gate.py','produce.py','measure.cpp','tiles.cpp','topology.cpp','cdt.cpp','compile.sh')}
    a['native_hashes']={str(f.relative_to(P)):sha(f) for f in (P/'src/check_clearance.py',P/'objects/clip.so',P/'objects/physical.so',P/'src/exchange.py',P/'terrain/sampler.py')}
    a['prior_regularize_sha256']=sha(PRIOR.parent/'regularize.py')
    np.savez(d/'review.npz',**review);np.savez(d/'measure.npz',**detail);save(d/'supports.json',rows)
    s.close();del payload,s,detail,rows,review
    precheck(a,a['measure'])
    a['contact_gate']=ray_gate(site,pending,a)
    a['files']={x:sha(d/x) for x in ('review.npz','measure.npz','supports.json','rays/hits.npz','rays/results.json','ready.json')}
    a['terrain_qa']='pass' if a['contact_gate']['no_new_early'] else 'blocked'
    save(d/'audit.json',a);require(a['terrain_qa']=='pass',('ray regression',site))
    require(sha(file)==load(d/'audit.json')['candidate_sha256'],'candidate hash drift')
    d.rename(root/site);return a

if __name__=='__main__':
    site,root=sys.argv[1:];start=time.time();print('BEGIN',site,flush=True)
    result=build(site,Path(root));print('GATED',site,result['faces_after'],'elapsed_s',round(time.time()-start,2),
        'peak_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)