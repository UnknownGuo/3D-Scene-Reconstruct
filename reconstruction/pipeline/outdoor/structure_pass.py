"""Optional broad-roof pass. Share only immutable sources. Keep every demoted observation in the parent."""
from spans import *
from builders import geometry,scope,floor_test,materials,seat
from lock_scene import mutable
import shutil
def input_links(root,dest):
    require(root!=dest and root.parent==dest.parent,'distinct local stage')
    qa=load(root/'assembly/qa.json')
    require(not qa['errors'] and qa['sha']==sha(root/'assembly/Scene.blend'),'unverified parent')
    for n in ['source.json','alignment.json','matches.db','dense_plan.json','depth.json','fusion.json','undistorted.json','semantic.json','models.json','matches.json','features.json','mvs','photos','sparse','metric','masks','geometry','map']:
        f=dest/n;src=root/n;require(src.exists(),'source '+n)
        if not f.is_symlink():require(not f.exists(),'reserved output');f.symlink_to(src)
        require(f.resolve()==src.resolve(),'input changed')
def revise_surface(land,p,groups):
    a={k:v.copy()for k,v in land.items()};original=measured_floor(a)
    frozen=(a['w']>0)|a['ambig']
    z=p['z'];modified=np.zeros_like(z,bool);removed=np.zeros_like(z,bool)
    projected=np.full_like(z,np.nan);zones=np.zeros_like(z,bool)
    for records,t,theta in groups:
        valid=t['area'];support=t['roof'];under=cells(sh.union_all([sh.from_geojson(b['polygon'])for b in records]),z.shape)
        relative=profile(under,theta)
        take=support&original&~frozen&((z-relative)>=2.8)
        require(not (take&~p['good']).any(),'wrong removal')
        # A previously measured roof is retained as a measurement of the elevated object.
        # Only the occluded ground underneath becomes a display hypothesis.
        close=dilation(valid,8)
        inside=(valid|under)&((a['src']==4)|((a['src']==0)&p['e']))
        leak=close&(a['src']==4)&(a['h']>relative+.65)
        fill=(take|inside|leak)&~frozen&~modified
        a['h'][fill]=relative[fill];a['a'][fill]=np.nan
        a['src'][fill]=4
        removed|=take;modified|=fill;zones|=under
        projected[fill]=relative[fill]
    preserved=original&~removed
    require(np.array_equal(land['h'][preserved],a['h'][preserved]) and np.array_equal(land['src'][preserved],a['src'][preserved]),'measured height drift')
    require(np.array_equal(land['h'][frozen],a['h'][frozen],equal_nan=True) and np.array_equal(land['w'],a['w']) and np.array_equal(land['level'],a['level'],equal_nan=True),'water drift')
    require(np.array_equal(measured_floor(a),preserved) and not (frozen&modified).any(),'wrong reference')
    require(np.any(preserved),'no external ground')
    a['dist']=nd.distance_transform_edt(~preserved)*.5
    a['dtm']=extend(a['h'],a['src']>0)
    a['r']=np.where(p['good'],z-a['dtm'],0)
    ground_class=extend(a['cls'],preserved)
    a['cls'][modified]=ground_class[modified]
    a['cls'][modified&(a['dist']>7.)]=0
    assets=dict(changes=modified,demoted=removed,projected=projected,section=zones)
    stats0=dict(withdrawn=int(removed.sum()),preserved=int(preserved.sum()),replaced_display=int((modified&~removed).sum()),
                withdrawn_height=stats((z-projected)[removed]),external_unchanged=True,water_unchanged=True)
    return a,assets,stats0
def combine(records,groups,p):
    new=[item for spans,_,_ in groups for item in spans]
    geom=[sh.from_geojson(t['polygon']) for t in new]
    footprint=sh.union_all(geom)
    require(abs(sum(z.area for z in geom)-footprint.area)<1.e-5,'overlapping envelopes')
    previous=[];replaced=[];partial=[];counter=max([int(q['id'][1:])for q in records]+[0])
    for item in records:
        poly=sh.from_geojson(item['polygon']);cross=footprint.intersection(poly)
        if cross.area>1.e-5:
            require(cross.area/poly.area>.10 or poly.area<120,'new section cuts across unrelated object')
            replaced.append(dict(id=item['id'],ratio=cross.area/poly.area))
        else:
            # A fragment on the visibility boundary is still visible but not eligible as a complete roof.
            mask=cells(poly,p['good'].shape);ring=dilation(mask,6)&~mask
            no_observation=float((~p['good'][ring]).mean()) if ring.any() else 1.
            if no_observation>.28:
                partial.append(dict(id=item['id'],missing=no_observation))
                item.update(clipped=True,review='partial roof near missing depth',status='candidate' if item['status']=='candidate' else 'review')
            previous.append(item)
    for j,item in enumerate(new):
        key='B%03d'%(counter+j+1);item['id']=key
    return previous+new,dict(replaced=replaced,clipped=partial,sections=[v['id'] for v in new])
def objects_away_from_roofs(old,buildings,a,mask,details):
    drops=[]
    full=sh.union_all([sh.from_geojson(r['polygon'])for r in buildings if r['id'] in details['sections']])
    for t in old:
        if t['status']=='candidate':continue
        c=np.array(t['center']);x,y=np.floor(c*2).astype(int)
        if full.covers(sh.Point(c)) or (mask[y,x] and abs(a['h'][y,x]-t['bottom'])>.65):
            drops.append(t['id'])
            t.update(status='candidate',review='upper level conflict, no demonstrated support from bare ground')
    return drops
def run(root,dest):
    mutable(dest)
    require(not (dest/'assembly').exists() and not (dest/'structure.json').exists(),'fresh location required')
    input_links(root,dest)
    q=Scene(dest,check=False)
    parent=root/'assembly';work=dest/'assembly'
    groups,data=assess(root)
    data.update(parent=root.name,code={n:sha(X/n) for n in ['plateaus.py','spans.py','structure_pass.py','BROAD.md']},
                old_scene=sha(parent/'Scene.blend'),source=q.source['digest'],applied=bool(groups))
    if not groups:
        for n in ['assembly','diagnostics']:
            require(not (dest/n).exists() and (root/n).is_dir(),'original outputs')
            (dest/n).symlink_to(root/n)
        save(dest/'structure.json',data);log('no structural changes');return
    work.mkdir()
    for n in ['grid.npz','plane.npz','water.npz','water.json','domain.json','evidence.json','semantic_votes.npz','vehicle_audit.json']:
        shutil.copyfile(parent/n,work/n)
    d,p,a=[arrays(parent/(n+'.npz'))for n in ['grid','plane','land']]
    revised,footprint,controls=revise_surface(a,p,groups)
    b,report=combine(load(parent/'buildings.json'),groups,p)
    report.update(controls)
    built=objects.raster(sh.union_all([sh.from_geojson(r['polygon'])for r in b]),q.shape)
    require(not (built&(a['w']>0)).any(),'proposed building crosses water')
    save(work/'buildings.json',b);np.save(work/'built.npy',built)
    persist(work/'section_evidence.npz',**footprint)
    persist(work/'land.npz',**revised)
    floor_test(q,work)
    log('sections',len(report['sections']),'reclassified',controls['withdrawn'],'preserved',controls['preserved'])
    # Keep the existing tree and vehicle measurements; reject coexistence with a new solid.
    for k in ['trees','vehicles']:
        old=load(parent/(k+'.json'))
        report[k+'_moved_to_candidates']=objects_away_from_roofs(old,b,revised,footprint['changes'],report)
        save(work/(k+'.json'),old)
    data['assembly']=report
    log('material re-projection')
    before=revised['h'].copy();folder=q.out;q.out=work
    try:materials(q,revised,d)
    finally:q.out=folder
    require(np.array_equal(before,revised['h'],equal_nan=True),'material layer changed surface')
    floor_test(q,work)
    vehicleaudit=load(work/'vehicle_audit.json')
    save(work/'vehicle_audit.json',dict(parent=vehicleaudit,structure_conflicts=report['vehicles_moved_to_candidates'],checks='Final support re-tested on re-opened scene.'))
    data['demotion_map']=sha(work/'section_evidence.npz')
    save(work/'facades.json',dict(exterior_sections=data['regions'],legacy=load(parent/'facades.json'),retired=report['replaced']))
    inventory=geometry(q,work)
    require(all(t['status']!='candidate' for t in inventory if t['id'] in report['sections']),'insufficient final views')
    data['output_inventory']=sha(work/'inventory.json');data['ground']=sha(work/'land.npz')
    save(dest/'structure.json',data)
if __name__=='__main__':
    base=path_for(sys.argv[1],sys.argv[2]);dest=path_for(sys.argv[1],sys.argv[3])
    with exclusive(dest,'structures'):run(base,dest)
