"""Measure the real spatial extent and the fixed-domain support of every candidate subtraction."""
from trials import *
from promote import priority
import heapq
def drainage(q):
    # Minimum overflow of a roof vertex along roof edges, to a boundary of the upper sheets.
    # Conservative mesh diagnostic, not a stormwater model.
    v=q['v'];f=q['f'];n=normal(v,f)
    roof=f[n[:,2]>.12*np.linalg.norm(n,axis=1)]
    ed,idx,n=edges(roof);src=np.unique(ed[n==1])
    h=np.full(len(v),np.inf);h[src]=v[src,2];G=defaultdict(list)
    for a,b in ed:G[a].append(b);G[b].append(a)
    queue=[(h[j],j)for j in src];heapq.heapify(queue)
    while queue:
        y,i=heapq.heappop(queue)
        if y>h[i]:continue
        for j in G[i]:
            z=max(y,v[j,2])
            if z<h[j]:
                h[j]=z;heapq.heappush(queue,(z,j))
    return h-v[:,2],src
def member_stats(c,mask,err,pre,res):
    if not np.any(mask):return dict(n=0)
    arrays=[robust_stats(x[mask])for x in (err,pre,res)]
    base,prior,new=[r['mean_clipped_1m']for r in arrays];delta=new-base
    return dict(n=int(mask.sum()),old=arrays[0],proposal=arrays[1],candidate=arrays[2],delta_m=delta,from_proposal_m=new-prior,
                outside_sensor_scale=bool(mask.sum()>=12 and delta>c['description']['noise_m']))
def geometry(q,g,r,c):
    v=q['v'];f=q['f'];n=normal(v,f);area=.5*np.linalg.norm(n,axis=1)
    old=c['old'][-1];pre=near(g['v'],g['f'],c['X'])[-1];new=near(q['v'],q['f'],c['X'])[-1]
    raw=c['masks'];allpts=raw['roof']|raw['wall'];drop,hull=drainage(q)
    regions=[];area_changed=[];evidence=[];detached=[];inner=[]
    oldq=c['q'];ss=c['X'];P=sh.points(ss[:,:2]);prior_noise=c['description']['noise_m']
    for idx,planes in enumerate(q['meta']['fit']['cap_rules']):
        p=np.asarray(planes);dev=abs(v[:,:2]@p[:,:2].T+p[:,2]-v[:,2:])
        # Whole triangles only. The candidate contains all unmodified old faces too.
        cover=np.max(dev[f],axis=1)<1.e-7
        changed=cover.any(1)
        main=cover[:,0]
        if not np.any(changed):continue
        region=sh.union_all(sh.polygons(v[f[changed],:2]));central=sh.union_all(sh.polygons(v[f[main],:2]))
        intersects=np.intersect1d(hull,np.unique(f[changed]))
        props=dict(index=idx,xy_m2=region.area,area_m2=area[changed].sum(),center_xy_m2=central.area,center_m2=area[main].sum(),
              faces=int(changed.sum()),center_faces=int(main.sum()),minimum_triangle_m2=float(area[changed].min()),
              area_by_plane=(area@cover.astype(float)).tolist(),faces_by_plane=cover.sum(0),touches_rim=bool(len(intersects)),n_vertices_at_rim=len(intersects),
              planarity_m=float(max([dev[np.unique(f[cover[:,j]]),j].max()for j in range(len(p))if cover[:,j].any()]or [0.])),
              sets_m2=[z.area for z in sh.get_parts(region)],contact_evidence=Counter(q['evidence'][changed].tolist()),
              upper_path_max_spill_m=np.max(drop[np.unique(f[changed])]),central_spill_m=np.max(drop[np.unique(f[main])])if main.any()else None,
              center_slope_deg=float(np.degrees(np.arctan(np.linalg.norm(p[0,:2])))),tested_controls={})
        for name,poly,d in [('center',central,.0),('cut',region,.0),('buffer_60cm',region,.60)]:
            inside=sh.dwithin(P,poly,d)
            props['tested_controls'][name]={k:member_stats(c,inside&mask,old,pre,new)for k,mask in [('roof',raw['roof']),('wall',raw['wall']),('overall',allpts)]}
        if main.any():
            inside=sh.dwithin(P,central,0.)
            mask=inside&raw['roof'];dd=abs(ss[mask,:2]@p[0,:2]+p[0,2]-ss[mask,2])
            props['center_z_m']=robust_stats(dd);props['confirmed_center']=int((dd<.25).sum())
            props['confirmed_center_views']=len(np.flatnonzero(np.any(c['sup'][:,mask][:,dd<.25],axis=1)))
        regions.append(props);area_changed.append(region)
    combined=sh.union_all(area_changed)
    occupied=np.floor(ss[:,:2]/2.).astype('i4')
    fixed={};counts={};local=[];total_data={}
    for field in ['roof','wall','roof_with_cues','vertical_including_roof_units']:
        domain=raw[field]
        base=member_stats(c,domain,old,pre,new)
        total_data[field]=base
        focus=domain&sh.dwithin(P,combined,.0)
        cells=np.unique(occupied[domain],axis=0)
        for a in cells:
            mask=domain&(occupied==a).all(1)
            item=member_stats(c,mask,old,pre,new)
            local.append(dict(**item,field=field,ij=a,members_in_cut=int((mask&focus).sum())))
    adjacent=[i for i in local if i['members_in_cut'] and i['field']in ('roof','wall')]
    within=[i for i in adjacent if i.get('outside_sensor_scale')]
    allbad=[i for i in local if i.get('outside_sensor_scale') and i['field']in ('roof','wall')]
    return dict(fixed_m=2,origin=[0,0],spatial='unchanged original 3D domain grouped by fixed XY 2m cells. >=12 measured points for comparison with per-building noise scale. Thin support is displayed, not approved as a post hoc substitute.',noise_m=prior_noise,regions=regions,
                all_partitions=total_data,local=local,relevant_cells=len(adjacent),changed_outside_noise=within,any_cell_outside_noise=allbad,
                losses_vs_template_n=int(np.sum((new-pre>.25)&allpts)),count=len(allpts),restricted=int(allpts.sum()))
def run(source,dst):
    roster=load(source/'inventory.json')['objects'];cases=[]
    for s in SITES:
        group=[r for r in roster if r['site']==s and r['nonplanar']]
        if not group:continue
        basis=inventory(s);info=cache(s);t=Terrain(s);overlay=inventory(s,M/'final4h/lod22')
        for r in group:
            k=r['id'];c=fixed(basis[k],t,info)
            tested=[];passed=[];old=shape_stats(basis[k],c,c['old'])[0]
            item=dict(site=s,id=k,base=old,observations=c['description'],runs=r['runs'],tests=tested,selected=None)
            for mode in r['runs']:
                if not 'outcome'in mode:continue
                h=load(mode['outcome']);z=h.get('tested')
                if not z:continue
                p=read(h['original']);q=read(z['file'])
                need(sha(z['file'])==z['sha256'] and sha(h['original'])==h['original_sha'],'hash change')
                diag=geometry(q,p,r,c)
                before=z['measured'];replay=shape_stats(q,c)[0]
                for attr,stat in before.items():
                    for key,x in stat.items():need(np.isclose(replay[attr][key],x,atol=1e-9,rtol=0),'metric mismatch')
                # Use the exact same automatic gate. Local sensitivity is shown independently.
                verdict=decision(q,c,z,old)
                need(verdict['eligible']==z['eligible']and verdict['reasons']==z['reasons'],'selection mismatch')
                accepted=z['eligible']and not h['against_live_neighbors']['new_blocks']['serious']and not h['against_live_volumes']['intersections']
                tmp=dict(mode=mode['mode'],path=mode['outcome'],mesh=z['file'],sha256=z['sha256'],passed=accepted,review=diag)
                tested.append(tmp)
                if accepted:passed.append((priority(z),mode['mode'],tmp))
                print(s,k,mode['mode'],accepted,'regions',[(round(r['center_m2'],2),r.get('confirmed_center'),r['center_faces'],r['touches_rim'],round(r['upper_path_max_spill_m'],3),r['tested_controls']['cut']['roof']['n'],round(r['tested_controls']['cut']['roof'].get('delta_m',0),3))for r in diag['regions']],
                      'local flags',len(diag['changed_outside_noise']),len(diag['any_cell_outside_noise']))
            if passed:
                p,mode,selected=min(passed)
                item.update(selected=mode,mesh=selected['mesh'],mesh_sha256=selected['sha256'],priority=p)
                print('FIRST',s,k,mode,p)
            cases.append(item);save(dst/s/(k+'.json'),item)
    save(dst/'summary.json',dict(n=len(cases),source=str(source),automatic=[{name:r[name]for name in ('site','id','selected','mesh','mesh_sha256','priority')}for r in cases if r['selected']],status='additional physical and local diagnostics retained, not in the 219 base'))
if __name__=='__main__':run(M/sys.argv[1],M/sys.argv[2])
