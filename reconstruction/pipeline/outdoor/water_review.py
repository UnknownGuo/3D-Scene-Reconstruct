"""Guarded, late water correction for a coarse model. No editing of upstream observations or object solids."""
from coreio import *
from observation import arrays,persist,extend
from builders import floor_test
from structure_pass import input_links
from water_consensus import bind
from lock_scene import mutable
import water_consensus
from scipy import ndimage as nd
from collections import Counter
import math
import shutil

def check_vote_packet(shape, mask):
    """Validate count and index contracts of water_consensus.projected before casting."""
    ids, counts = mask['indices'], mask['count']
    az, pos = mask['azimuth'], mask['yes']
    require(ids.ndim == 1 and ids.dtype.kind in 'iu', 'invalid water indices')
    require(np.all(ids >= 0) and np.all(ids < math.prod(shape)), 'water index out of range')
    # The projector uses flatnonzero. Avoid sorting again for its normal ordered output.
    require(np.all(ids[1:] > ids[:-1]) or np.unique(ids).size == ids.size,
            'duplicate water index')
    require(counts.shape == (ids.size, 9) and az.ndim == 2 and az.shape == pos.shape
            and az.shape[0] == ids.size and az.shape[1] > 0, 'water vote dimensions')
    for field in (counts, az, pos):
        # One observation per camera. The producer limits the camera count to fit uint16.
        require(field.dtype.kind in 'iu' and np.all(field >= 0)
                and np.all(field <= np.iinfo(np.uint16).max), 'invalid water vote count')
    _, n, wet, detector, segmenter, conflict, dry, near, _ = counts.astype('i').T
    require(np.all((detector <= wet) & (segmenter <= wet) & (wet <= detector + segmenter)),
            'inconsistent water vote union')
    require(np.all((wet + conflict <= n) & (wet + dry <= n) & (near <= n)),
            'inconsistent water evidence')
    # Overhead views may have no azimuth bin.
    require(np.all(pos <= az) and np.all(pos.sum(axis=1) <= wet)
            and np.all(az.sum(axis=1) <= n), 'inconsistent directional votes')


def link_gate(s,mask,level):
    check_vote_packet(s, mask)
    # Columns in the source index are total rays, usable, positive, SAM, ADE,
    # conflict, dry support, level support and occluded.
    v,n,yes,det,seg,bad,dry,close,occ=mask['count'].astype('i').T
    pos=mask['yes'].astype('i')
    directions=np.count_nonzero((pos>=2)&(2*pos>=mask['azimuth']),axis=1)
    ok=(n>=8)&(yes*5>=n*3)&(det>=3)&(seg>=3)&(bad*6<=n)&(occ<=n)&(directions>=3)
    require((v==n+occ).all() and (yes<=n).all() and (det<=n).all() and (seg<=n).all(),'impossible vote counts')
    def full(a):
        out=np.zeros(s,dtype=a.dtype);out.flat[mask['indices']]=a;return out
    return dict(clear=full(ok),observations=full(n),wet=full(yes),detector=full(det),auxiliary=full(seg),
                conflict=full(bad),directions=full(directions),plane=level)


def characterize(group,plane,grid,evidence):
    valid=group&plane['good']&np.isfinite(plane['z'])
    y,x=np.where(valid)
    if len(x)<24:return None
    z=plane['z'][valid]
    design=np.stack([.5*(x-x.mean()),.5*(y-y.mean()),np.ones(len(x))],axis=1)
    ab=np.linalg.lstsq(design,z,rcond=None)[0]
    span=float(np.ptp(design@ab))
    dense=valid&(grid['num']>=12)&(grid['agree']>=12)
    return dict(area=int(group.sum()),coverage=float(valid.sum()/group.sum()),
                dense=float(dense.sum()/group.sum()),tilt=float(np.linalg.norm(ab[:2])),
                span=span,median=float(np.median(z)),p90=float(np.percentile(abs(z-design@ab),90)),
                cross_support=float(np.median(evidence['auxiliary'][group]/np.maximum(1,evidence['observations'][group]))))


def solid_bed(features,stable):
    return features is not None and not stable and features['dense']>.80 and features['tilt']>.06 and \
        features['span']>.7 and features['p90']<.45 and features['cross_support']<.10


def active_solid(out):
    blocked=np.load(out/'built.npy').astype(bool)
    # Buffer actual vehicle geometry and wheel coordinates. A constant radius is unreliable
    # for mixed sizes and poses. Include candidate vehicles and all tree stem locations.
    assets={}
    for t in load(out/'inventory.json'):
        if t['cls']=='building':continue
        x,y=np.array(t['center'][:2])*2
        radius=1.0
        if t['cls']=='vehicle':
            key=t['template']
            if key not in assets:
                path=P/'assets/vehicles'/(key+'.npz')
                require(path.resolve()==path and path.parent==P/'assets/vehicles','bad template')
                with np.load(path) as f:assets[key]=(np.vstack([f['v'],f['contacts']]),sha(path))
            local,digest=assets[key]
            require(digest==t['asset'],'wrong vehicle')
            scale=np.asarray(t.get('template_scale',[1.,1.,1.]))
            R=np.array(t['R'])
            require(np.allclose(R@R.T,np.eye(3),atol=1.e-4),'vehicle pose')
            xy=((local*scale)@R.T)[:,:2]
            radius=np.linalg.norm(xy,axis=1).max()+1.
        # Include whole cell whenever its centre is within a half-diagonal of the buffer.
        r=radius*2+np.sqrt(.5)
        i,j=int(x),int(y)
        u,v=int(np.ceil(r)),int(np.ceil(r))
        yy,xx=np.ogrid[max(0,j-v):min(blocked.shape[0],j+v+1),max(0,i-u):min(blocked.shape[1],i+u+1)]
        if yy.size and xx.size:
            blocked[yy,xx]|=(xx+.5-x)**2+(yy+.5-y)**2<=r*r
    return blocked


def grow(seed,domain,ok,block):
    keep=seed&domain
    if keep.sum()<24:return np.zeros_like(seed)
    allow=domain&ok&~block&~seed
    connected=nd.binary_propagation(keep,mask=keep|allow)
    return connected&allow


def classify(a,w,p,g,direct,blocked,raw,report):
    old=a['w']>0
    stable=a['w']==2
    groups=raw['groups'];plane=raw['level']
    ev=link_gate(old.shape,raw,plane)
    # The projection file contains eight sectors and one row per footprint cell.
    require(groups.shape == plane.shape == old.shape and raw['azimuth'].shape[1] == 8
            and np.array_equal(raw['indices'], np.flatnonzero(groups)),
            'water projection footprint mismatch')
    usable, positive = raw['count'][:, 1:3].astype(np.int64).T
    overhead = usable - raw['azimuth'].sum(axis=1, dtype=np.int64)
    unbinned_wet = positive - raw['yes'].sum(axis=1, dtype=np.int64)
    require(np.all(unbinned_wet <= overhead), 'missing directional water votes')
    add=np.zeros_like(old);bed=np.zeros_like(old);adjust=np.zeros_like(old)
    observations=np.isin(a['src'],[1,3]);cert=np.zeros_like(old)
    results=[]
    require(np.array_equal(a['w'],w['w']) and np.array_equal(a['level'],w['level'],equal_nan=True),'different geometry and water records')
    for ref in report['groups']:
        part=(groups==ref['id'])
        seed=part&old
        item=dict(group=ref['id'],before=int(seed.sum()),add=0,withdraw=0,shift=0)
        results.append(item)
        if not seed.any():
            item['action']='rejected by earlier evidence';continue
        # A group split by an independent upstream veto cannot be used to recover the vetoed part.
        if int(seed.sum())!=ref['seed'] or (seed&stable).sum()!=ref['stable']:
            item['action']='changed upstream classification';continue
        h=ref['level']
        require((plane[part]==np.float32(h)).all() and np.all(a['level'][stable&part]==np.float32(h)),'distinct locked levels')
        features=characterize(part,p,g,ev);item['profile']=features
        if solid_bed(features,stable[part].any()):
            if (p['good'][seed]).all() and np.isfinite(p['z'][seed]).all() and not blocked[seed].any():
                bed|=seed
                item.update(action='withdraw sloping temporary surface',withdraw=int(seed.sum()))
            else:item['action']='no bed support'
            continue
        if features is None or features['tilt']>.05 or abs(features['median']-h)>1.0:
            item['action']='insufficient near-level evidence';continue
        high=p['good']&(g['num']>=8)&(g['agree']>=8)&(p['z']>h+1.15)
        dry=direct|blocked|high|~p['e']
        if 'disputed' in w:dry|=w['disputed']
        growth=grow(seed,part,ev['clear'],dry)
        if not growth.any():
            item['action']='no corroborated extension';continue
        # Each anchor being reclassified has multi-model, multi-direction water evidence.
        take=growth&observations
        change=seed&~stable&(a['level']!=np.float32(h))
        add|=growth;adjust|=change;cert|=take
        item.update(action='join repeated water observations',add=int(growth.sum()),
                    previous_anchor=int(take.sum()),previous_gap=int((growth&a['ambig']).sum()),
                    shift=int(change.sum()),level=h,minimum_directions=int(ev['directions'][growth].min()),
                    weakest_fraction=float(np.min(ev['wet'][growth]/ev['observations'][growth])),
                    retained_direct=int((direct&part).sum()),protected=int((blocked&part).sum()),
                    high_object=int((high&part&~old).sum()))
    require(not (add&(old|direct|blocked|~ev['clear'])).any(),'unapproved addition')
    require(not (bed&((a['w']!=4)|blocked)).any() and not (adjust&stable).any(),'changed stable water')
    require(np.array_equal(cert,observations&add),'unexplained ground removal')
    return dict(add=add,retire=bed,adjust=adjust,prior_anchor=cert,**ev),results


def update(a,water,materials,p,g,semantics,delta):
    mask=delta['add'];retire=delta['retire'];shift=delta['adjust']
    before={k:v.copy()for k,v in a.items()}
    a={k:v.copy()for k,v in a.items()}
    w={k:v.copy()for k,v in water.items()}
    m={k:v.copy()for k,v in materials.items()}
    a['h'][mask]=np.nan;a['a'][mask]=np.nan;a['src'][mask]=0
    a['w'][mask]=4;a['level'][mask|shift]=delta['plane'][mask|shift]
    a['ambig'][mask]=False;a['cls'][mask]=6
    m['reason'][mask]=5
    # Recovered sloped beds stay display-only even when densely measured.
    a['w'][retire]=0;a['level'][retire]=np.nan;a['ambig'][retire]=False
    a['h'][retire]=p['z'][retire];a['src'][retire]=4;a['a'][retire]=np.nan
    hard=retire&(semantics['scores'][:,:,1]>=5)&(g['vote'][:,:,1]>=.30)
    a['cls'][retire]=0;a['cls'][hard]=2;m['reason'][retire]=0;m['reason'][hard]=4
    # No road evidence is added from the display class.
    require(not m['direct'][mask|retire].any(),'dry anchor overlapped')
    obs=np.isin(a['src'],[1,3]);was=np.isin(before['src'],[1,3])
    require(np.array_equal(obs,was&~delta['prior_anchor']),'changed ground membership')
    require(np.array_equal(before['h'][obs],a['h'][obs]) and np.array_equal(before['src'][obs],a['src'][obs]),'ground perturbation')
    stable=before['w']==2
    require(np.array_equal(a['w']==2,stable) and np.array_equal(before['level'][stable],a['level'][stable]),'stable level changed')
    require(np.all(np.isfinite(a['level'])==(a['w']>0)) and not ((a['src']>0)&(a['w']>0)).any(),'water overlap')
    require(np.array_equal(before['h'][~(mask|retire)],a['h'][~(mask|retire)],equal_nan=True),'external surface drift')
    a['dist']=nd.distance_transform_edt(~obs)*.5
    a['dtm']=extend(a['h'],a['src']>0)
    a['r']=np.where(p['good'],p['z']-a['dtm'],0)
    w.update(w=a['w'],level=a['level'],un=a['ambig'])
    w['body'][retire]=0
    return a,w,m


def provenance(root,tag):
    path_for(root.parent.name,tag)
    where=X/'checks'/root.parent.name/tag
    require(where.resolve()==where,'invalid evidence path')
    index=load(where/'record.json')
    origin=path_for(root.parent.name,index['run'])
    require(index['site']==root.parent.name and bind(origin)==index['binding'],'sources changed')
    require(sha(where/'observation.npz')==index['data'] and sha(water_consensus.__file__)==index['driver'],'projection changed')
    require(index['contract']==sha(X/'SURFACE_REVIEW.md'),'protocol drift')
    for n,h in index['binding'].items():
        if n not in ('map/water.npz','map/water.json'):require(h==sha(root/n),n+' changed')
    return arrays(where/'observation.npz'),index,sha(where/'record.json')


def plan(root,tag):
    r=root/'assembly'
    raw,proof,ref=provenance(root,tag)
    a,w,p,g,mat=[arrays(r/(n+'.npz')) for n in ['land','water','plane','grid','materials']]
    delta,items=classify(a,w,p,g,mat['direct'],active_solid(r),raw,proof)
    log(root.parent.name,[(v['group'],v['action'],v['before'],v['add'],v['withdraw'],v['shift']) for v in items])
    return delta,items,ref,(a,w,p,g,mat),raw


def check_body_ledger(water, records, total, stage):
    """Check JSON records against the grid without allocating up to the largest ID."""
    body, level, wet = water['body'], water['level'], water['w'] > 0
    require(body.shape == level.shape == wet.shape and body.dtype.kind in 'iu',
            stage + ' water grid shape or ID type')
    require((body >= 0).all() and np.array_equal(body > 0, wet),
            stage + ' water ID mask')
    require(type(total) is int and total == int(wet.sum()), stage + ' water total')
    by_id = {}
    for record in records:
        key, cells, z = record['id'], record['cells'], record['level']
        require(type(key) is int and key > 0 and key not in by_id,
                stage + ' invalid or duplicate water ID ' + str(key))
        require(type(cells) is int and cells > 0 and type(z) in (int, float)
                and math.isfinite(z), stage + ' invalid water record ' + str(key))
        by_id[key] = record
    ids, inverse, counts = np.unique(body[wet], return_inverse=True, return_counts=True)
    keys = ids.tolist()
    require(set(keys) == set(by_id), stage + ' water ID mismatch')
    for key, count in zip(keys, counts.tolist()):
        require(by_id[key]['cells'] == count, stage + ' water cell count ' + str(key))
    # The producer stores a float level per body in JSON and casts it into the grid.
    require(level.dtype.kind == 'f', stage + ' water level dtype')
    heights = np.array([by_id[key]['level'] for key in keys], dtype=level.dtype)
    z = level[wet]
    require(np.isfinite(z).all() and np.array_equal(z, heights[inverse.ravel()]),
            stage + ' mixed water levels')


def run(root,dest,tag):
    require(not dest.exists(),'new output directory required')
    mutable(dest)
    changes,items,ref,parts,raw=plan(root,tag)
    base=root/'assembly'
    a,w,p,g,mat=parts
    old=load(base/'water.json')
    check_body_ledger(w,old['bodies'],old['cells'],'parent')
    primary=changes['add'];bed=changes['retire']
    if not (primary|bed|changes['adjust']).any():
        log('no eligible changes, retained',root.name);return
    with exclusive(dest,'water'):
        input_links(root,dest)
        out=dest/'assembly';out.mkdir()
        for n in ['grid.npz','plane.npz','domain.json','semantic_votes.npz','evidence.json','vehicle_audit.json',
                  'inventory.json','solids.npz','buildings.json','trees.json','vehicles.json','facades.json','built.npy','section_evidence.npz']:
            src=base/n
            if src.is_file():
                shutil.copyfile(src,out/n)
                require(sha(out/n)==sha(src),'failed to copy '+n)
        aft,water,covered=update(a,w,mat,p,g,arrays(out/'semantic_votes.npz'),changes)
        changed=primary|changes['adjust']
        records=[]
        for record in old['bodies']:
            m=(w['body']==record['id'])&~(changed|bed)
            if not m.any():continue
            records.append(dict(record,cells=int(m.sum())))
        seq=max([x['id'] for x in old['bodies']]+[0])
        for item in items:
            mask=changed&(raw['groups']==item['group'])
            if not mask.any():continue
            seq+=1;water['body'][mask]=seq
            records.append(dict(id=seq,source='temporary',level=item['level'],cells=int(mask.sum()),
                               added=item['add'],adjusted=item['shift'],witness_group=item['group']))
        require(np.array_equal(water['body']>0,water['w']>0) and sum(t['cells'] for t in records)==int((aft['w']>0).sum()),'water indices')
        for t in records:
            z0=water['level'][water['body']==t['id']]
            require(len(z0)==t['cells'] and np.allclose(z0,t['level']),'mixed water levels')
        check_body_ledger(water,records,int((aft['w']>0).sum()),'child')
        persist(out/'land.npz',**aft);persist(out/'materials.npz',**covered);persist(out/'water.npz',**water)
        persist(out/'water_evidence.npz',**changes)
        stats0=dict(parent=root.name,parent_sha=sha(base/'Scene.blend'),record=ref,
                    code=sha(__file__),detail=items,old_water=int((a['w']>0).sum()),old_disputed=int(a['ambig'].sum()),
                    new_water=int((aft['w']>0).sum()),new_disputed=int(aft['ambig'].sum()),
                    added=int(primary.sum()),returned_bed=int(bed.sum()),shifted=int(changes['adjust'].sum()),
                    former_ground=int(changes['prior_anchor'].sum()),retained_ground=int(np.isin(aft['src'],[1,3]).sum()),
                    direct_preserved=int(covered['direct'].sum()),evidence=sha(out/'water_evidence.npz'))
        save(out/'water.json',dict(bodies=records,rejected=old['rejected'],cells=stats0['new_water'],review=stats0))
        save(out/'materials.json',dict(frequencies=np.bincount(aft['cls'][aft['src']>0],minlength=8),
                road_direct=int(covered['direct'].sum()),unknown_observed=int(((aft['cls']==0)&(aft['src']==1)).sum())))
        coarse=load(base/'coarse.json')
        require(sha(out/'inventory.json')==coarse['inventory'] and sha(out/'solids.npz')==coarse['mesh_sha'],'object drift')
        coarse.update(height=sha(out/'land.npz'))
        save(out/'coarse.json',coarse)
        floor_test(None,out)
        save(dest/'surface.json',stats0)
        log('scene prepared',stats0['new_water'],'changed anchors retained in',root.name)


if __name__=='__main__':
    site,batch,tag,name=sys.argv[1:]
    run(path_for(site,batch),path_for(site,name),tag)
