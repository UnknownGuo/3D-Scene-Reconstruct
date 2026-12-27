"""Matched terrain engineering evidence; no rendering, no modification of inputs."""
from ground import np,load,sha,json,os,sys,Path,HERE,PRIOR,P,require,inputs,turns,WATER

def hinges(v,f,mat):
    # Geometric dihedrals without split/custom normals: dry/dry top neighbours.
    # Shared edge length is the projected (plan) length, not a per-face vote.
    # Include all slopes and crests. There is no bend cutoff for inclusion.
    v=np.asarray(v,'f4').astype(float);f=np.ascontiguousarray(f[mat!=WATER],dtype='i4')
    normals=np.empty((len(f),3),float)
    for b in range(0,len(f),200000):
        t=slice(b,b+200000);p=v[f[t]];normals[t]=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    require((normals[:,2]>=0).all(),'flipped dry triangle')
    top=normals[:,2]>0;f=f[top];normals=normals[top]
    area=float(normals[:,2].sum()*.5);normals/=np.linalg.norm(normals,axis=1)[:,None]
    keys=np.empty((len(f),3),'i8');nv=len(v)
    for i in range(3):
        a,b=f[:,i],f[:,i-1];keys[:,i]=np.minimum(a,b).astype('i8')*nv+np.maximum(a,b)
    flat=keys.ravel();order=np.argsort(flat,kind='stable');sortkey=flat[order]
    pair=np.flatnonzero(sortkey[1:]==sortkey[:-1]); del keys,flat
    result=dict(dry_top_faces=len(f),area_xy_m2=area,dry_pairs=len(pair),length_m=0.,angle_rad_m=0.,ge15_m=0.,ge30_m=0.)
    for b in range(0,len(pair),200000):
        j=pair[b:b+200000];k=sortkey[j]
        length=np.linalg.norm(v[k//nv,:2]-v[k%nv,:2],axis=1)
        u=normals[order[j]//3];w=normals[order[j+1]//3]
        a=np.arctan2(np.linalg.norm(np.cross(u,w),axis=1),(u*w).sum(1))
        result['length_m']+=float(length.sum());result['angle_rad_m']+=float((a*length).sum())
        for level in (15,30):result['ge%d_m'%level]+=float(length[a>=np.radians(level)].sum())
    result['rad_per_m']=result['angle_rad_m']/area if area else None
    return result

VERSIONS=('frozen','round1','round2')

def paired(a,roster):
    site=a['site'];old=roster['hard_zero']['sites'][site];m=a['measure'];gate=a['contact_gate'];s=a['support']
    require(m['all_centres']==roster['denominators']['sites'][site]['total'] and m['missing']==0,'incomplete area')
    require(s['supports']==roster['supports']['per_site'][site] and (s['max_gap_delta_m'] or 0.)<=1e-7,'missing support')
    require(old['total_rays']==gate['total'] and gate['no_new_early'],'wrong rays')
    # The registry has both the original ledger and explicitly logged updates.
    # The comparison always binds the actual hash, never a list of site names.
    matches=[k for k,v in roster.items() if k.endswith('_change') and isinstance(v,dict) and v.get('mesh')==a['source_sha256']]
    source='hard_zero'
    if old['mesh']!=a['source_sha256']:
        require(len(matches)==1 and roster[matches[0]]['rays']==gate['total'],'missing published revision')
        source=matches[0]
    info={'ledger_mesh_source':source,'total':gate['total']}
    for name,tag in [('wheel','wheel'),('wall_foot','wall')]:
        p=[gate['comparisons'][k][name] for k in VERSIONS];t=m['contact_targets'][name]
        require(t['count']==t['exact'] and (t['round1_vs_frozen_m'].get('max') or 0.)<1.e-8,'contact mismatch')
        for d in p:
            require(d['rays']==old[tag+'_rays'] and len(d['early'])==old[tag+'_early'] and
                 len(d['dual'])==d['inferred_dual']==old[tag+'_supported']==0 and d['early']==p[0]['early'] and
                 d['targets']==p[0]['targets'],'changed witness or contact counts')
            if source!='hard_zero':
                require(roster[source][name]==dict(rays=d['rays'],early=len(d['early'])),'different revised contact')
        info[name]=dict(rays=p[2]['rays'],early=len(p[2]['early']),dual=len(p[2]['dual']),targets=t['count'],
                        exact=t['exact'],affected_targets=len(set(p[2]['targets'])),legacy_ids=p[2]['early'])
    return info

def canopy_zones(md,prev,current):
    # All crowns get the same two-metre collar; the object ID is not a modelling input.
    c=current['cliff'];w=current['after'].shape[1]+1
    pos=np.stack([c%w,c//w],axis=-1)*.5+current['bounds'][:2]
    lo,hi=pos.min(1),pos.max(1);shift=[q['delta'].reshape(-1,2) for q in (prev,current)];out={}
    for k,ent in md['entities'].items():
        if ent['kind']!='canopy':continue
        a,b=np.asarray(ent['bbox_m'])[:,:2];pick=(lo[:,0]>=a[0]-2)&(lo[:,1]>=a[1]-2)&(hi[:,0]<=b[0]+2)&(hi[:,1]<=b[1]+2)
        info=[turns(c[pick],d,w) for d in shift]
        out[k]=dict(aabb_xy_m=[a.tolist(),b.tolist()],segments=int(pick.sum()),
            corners_ge75=[i['corners_ge75_after'] for i in info],turn_rad=[i['turn_after_rad'] for i in info])
    return out

def gate_hinges(rows):
    new=rows['round2'];old=rows['round1']
    require(new['rad_per_m']<old['rad_per_m'] and new['ge15_m']<=old['ge15_m'] and
            new['ge30_m']<=min(old['ge30_m'],rows['frozen']['ge30_m']),('dihedral regression',rows))
    return True

def background_diff(old,new,key):
    def events(tab):
        m=tab['type']==key;idx=tab['index'];suspect=m&tab['confirmed']&(tab['z_gap']>2.)
        return set(idx[m].tolist()),set(idx[suspect&(tab['source']!=0)].tolist()),set(idx[suspect&(tab['source']==0)].tolist())
    before,b,obs=events(old);after,a,_=events(new);gained=a-b
    return dict(new_early=len(after-before),lost_early=len(before-after),fresh_above2_ids=sorted(gained-before),
        now_nonobserved_ids=sorted(gained&obs),changed_confirmation_or_margin_ids=sorted((gained&before)-obs),
        retired_above2_ids=sorted(b-a),baseline_estimated_repeat_gt2m=len(b),candidate_estimated_repeat_gt2m=len(a))

def site_evidence(site,root,roster):
    import geometry as gg
    from rays_gate import contact
    path=root/site;a=load(path/'audit.json');m=a['measure'];summary=paired(a,roster)
    raw,_,manifest,md=inputs(site);require(sha(manifest)==a['manifest_sha256'],'manifest')
    require(a['terrain_qa']=='pass' and all(sha(path/k)==v for k,v in a['files'].items()),'supplement detached')
    require(sha(path/'Terrain.npz')==a['candidate_sha256'] and sha(PRIOR/site/'Terrain.npz')==m['prior_sha256'],'terrain mismatch')
    with np.load(PRIOR/site/'review.npz') as pr,np.load(path/'review.npz') as cur:
        zones=canopy_zones(md,pr,cur)
    require(len(zones)==a['canopy']['checked'],'missing canopy')
    dihedrals={};frames=[];counts={};support=a['support'].copy();actual=load(path/'supports.json')
    for ver,data in zip(VERSIONS,(raw,PRIOR/site/'Terrain.npz',path/'Terrain.npz'),strict=True):
        folder=path/'rays' if ver=='round2' else HERE/'reference_rays'/ver/site
        row,result=contact(folder);frames.append(result['frames']);comp=a['contact_gate']['comparisons'][ver]
        require(sha(data)==result['mesh'] and all(r==comp[k] for k,r in row.items()),'rays mismatch')
        with np.load(data) as t:
            v,f,mat=t['v'],t['f'],t['mat'];counts[ver]=len(f)
            dihedrals[ver]=hinges(v,f,mat)
            if ver=='round1':
                sheet=gg.Sheet(v,f);old,ids=gg.support(site,sheet,t,md);sheet.close()
                require(ids.keys()==actual.keys() and old['supports']==support['supports'],'changed support list')
                worst=0.
                for uid,d in ids.items():
                    other=actual[uid]
                    require(d['contacts']==other['contacts'] and [x['id'] for x in d['parts']]==[x['id'] for x in other['parts']],'support ID changed')
                    for k in ('physical_m','nominal_m'):
                        worst=max(worst,float(abs(np.asarray(d[k])-other[k]).max()))
                require(worst<=1e-7,'prior support regression');support['max_vs_round1_m']=worst if len(ids) else None
    require(list(counts.values())==[a['faces_before'],m['prior_triangles'],a['faces_after']] and len(set(frames))==1,'version mismatch')
    summary['frames']=frames[0]
    bg={k:{j:a['contact_gate']['comparisons'][k]['background'][j] for j in ('rays','early','dual_view','repeat_gt2m_vertical')} for k in VERSIONS}
    diffs={};idx=load(P/'work/lines'/site/'rays.json')['kind'].index('background')
    with np.load(path/'rays/hits.npz') as current:
        for ver in ('frozen','round1'):
            with np.load(HERE/'reference_rays'/ver/site/'hits.npz') as before:
                d=background_diff(before,current,idx);diffs[ver]=d
                require(d['baseline_estimated_repeat_gt2m']==bg[ver]['repeat_gt2m_vertical'] and
                        d['candidate_estimated_repeat_gt2m']==bg['round2']['repeat_gt2m_vertical'],'background flags drift')
    return dict(background_diff=diffs,site=site,sha256=sha(path/'Terrain.npz'),audit_sha256=sha(path/'audit.json'),faces=counts,
           reduction_percent=100*(1-counts['round2']/counts['round1']),dihedral=dihedrals,canopy_zones=zones,canopy=a['canopy'],
           ledger=summary,background=bg,stencils=m['by_surface'],support=support,curves=m['curves'],
           geometry={k:a[k] for k in ('area_xy_m2','max_xy_shift_m','height_only_delta_bound_m','vertical_smooth_vertices','internal_open_edges',
             'non_manifold_edges','nonmanifold_vertices','degenerate_faces','self_intersections','euler','protected_top_faces_exact','observed_faces_relabelled_inferred')},
           cells=m['all_centres'],missing=m['missing'],centre_change_m=m['abs_dz_at_same_xy_m'],
           matched_vector_edges=m['matched_vector_edges'],cdt_final=a['cdt'][-1],risers=a['risers'],specks=a['specks'],
           water=a['water'],folds_restored=a['restored_stencils_yx'],canopy_first_failures=a['canopy_first_failures_m'])

def combine(reports):
    d=list(reports.values());total=lambda f:sum(f(a) for a in d)
    def group(f):return {v:total(lambda x:f(x,v)) for v in VERSIONS}
    def weighted(k,ver):
        rows=[x['stencils'][k][ver] for x in d];n=sum(t['n'] for t in rows)
        return dict(n=n,mean_mm=(1000*sum(t['n']*t.get('mean',0.) for t in rows)/n if n else None),
                    bend_ge15=sum(t['bend_ge15'] for t in rows),bend_ge30=sum(t['bend_ge30'] for t in rows))
    counts=group(lambda x,v:x['faces'][v])
    a={k:{v:weighted(k,v) for v in VERSIONS} for k in d[0]['stencils']}
    return dict(faces=counts,reduction_percent=100*(1-counts['round2']/counts['round1']),
        centres=total(lambda x:x['cells']),missing=total(lambda x:x['missing']),
        verified_material_segments=total(lambda x:x['matched_vector_edges']),stencils=a,
        support={k:total(lambda x:x['support'][k]) for k in ('vehicles','whole_tires','track_end_zones','supports','warnings','hard_failures')},
        gap_max_m=max((x['support']['physical_m'].get('max') or 0.) for x in d),
        max_support_delta_m=max(max((x['support'][k] or 0.) for x in d) for k in ('max_gap_delta_m','max_vs_round1_m')),
        canopy_count=total(lambda x:x['canopy']['checked']),high_islands=total(lambda x:x['water']['high_islands']),
        frames=total(lambda x:x['ledger']['frames']),rays=total(lambda x:x['ledger']['total']),
        contacts={k:{j:total(lambda x:x['ledger'][k][j]) for j in ('targets','exact','rays','early','dual','affected_targets')} for k in ('wheel','wall_foot')},
        background={k:group(lambda x,v:x['background'][v][k]) for k in d[0]['background']['frozen']},
        defects={k:total(lambda x:x['geometry'][k]) for k in ('internal_open_edges','non_manifold_edges','nonmanifold_vertices','degenerate_faces','self_intersections')},
        risers={k:total(lambda x:x['risers'][k]) for k in d[0]['risers']},
        corners_ge75={k:group(lambda x,v:x['curves'][v][k]['corners_ge75']) for k in ('shoreline','road','green','materials','steps')},
        specks=group(lambda x,v:x['curves'][v]['tiny_dry_components']),
        dihedral={k:group(lambda x,v:x['dihedral'][v][k]) for k in ('area_xy_m2','angle_rad_m','ge15_m','ge30_m','dry_pairs')},
        max_overlay_z_m=max(x['geometry']['height_only_delta_bound_m'] for x in d),
        max_xy_m=max(x['geometry']['max_xy_shift_m'] for x in d),max_fixed_xy_dz_m=max(x['centre_change_m']['max'] for x in d))

def main(root,proofs,replay,out,sites):
    from produce import save
    import csv
    reg=P/'revision2/sight/registry.json';roster=load(reg);comp=load(proofs);same=load(replay)
    known=os.environ['SITES'].split();sites=sites or known
    require(HERE in out.resolve().parents and len(set(sites))==len(sites) and set(sites)<=set(known),'out of scope')
    out.mkdir();reports={};files=0
    for s in sites:
        p=comp['sites'][s];rr=same['sites'][s]
        require(p['topology_equal'] and p['labels_equal'] and p['independent_copy'] and
             sha(PRIOR.parent/'fork_ground.py')==p['fork_sha256'] and p['terrain_sha256']==rr['Terrain.npz'],'consumer drift')
        require(all(sha(root/s/k)==h for k,h in rr.items()),'post-replay drift');files+=len(rr)
        row=site_evidence(s,root,roster);reports[s]=row;save(out/(s+'.json'),row)
        gate_hinges(row['dihedral'])
        print('AUDITED',s,row['faces'],[round(row['dihedral'][v]['rad_per_m'],5)for v in VERSIONS],flush=True)
    totals=combine(reports);full=set(sites)==set(known)
    if full:
        require(same['full_roster'] and comp['full_roster'],'incomplete receipts')
        for k,values in totals['contacts'].items():
            require(values['rays']==roster['hard_zero'][k]['rays'] and values['early']==roster['hard_zero'][k]['early'] and
                    values['dual']==roster['hard_zero'][k]['supported'],'contact totals')
        require(totals['support']['supports']==roster['supports']['total_points'],'support totals')
    with (out/'metrics.csv').open('x',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['site','version','faces','tiny_dry_components','shore_ge75','road_ge75','green_ge75','steps_ge75',
              'stencils','mean_mm','bend_ge15','bend_ge30','dry_dihedral_rad_per_m','dry_ge15_m','dry_ge30_m','background_early','background_dual'])
        for site,x in reports.items():
            for v in VERSIONS:
                m=x['curves'][v];q=x['stencils']['all_continuous'][v];d=x['dihedral'][v];bg=x['background'][v]
                writer.writerow([site,v,x['faces'][v],m['tiny_dry_components'],*[m[k]['corners_ge75'] for k in ('shoreline','road','green','steps')],
                         q['n'],1000*q['mean'],q['bend_ge15'],q['bend_ge30'],d['rad_per_m'],d['ge15_m'],d['ge30_m'],bg['early'],bg['dual_view']])
    save(out/'summary.json',dict(full_roster=full,verified_files=files,sites=sites,totals=totals,sha256={str(f):sha(f)for f in
          [proofs,replay,reg,Path(__file__),out/'metrics.csv',*[out/(s+'.json')for s in sites]]},
          limits='Engineering comparison only. Background dual counts depend on evidence downgrades; not a fresh multiview adjudication. Dihedrals include genuine crests.'))

if __name__=='__main__':main(*map(Path,sys.argv[1:5]),sys.argv[5:])
