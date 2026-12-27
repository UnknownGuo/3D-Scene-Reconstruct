"""Bind byte-identical buildings to a new terrain only after replaying changed quantities."""
from trials import *
from seat import closure
import shutil
OLD=M/'product4'
NEW=M/'final4h'
def identical(a,b):
    return json.dumps(a,sort_keys=True,default=default)==json.dumps(b,sort_keys=True,default=default)
def field_delta(start,end):
    need(start.shape==end.shape and start.bounds==end.bounds and start.step==end.step,'incompatible domains')
    zone=np.any(start.z!=end.z,axis=2)|(start.ev!=end.ev)|(start.mat!=end.mat)|(start.group!=end.group)
    xy=np.argwhere(zone)[:,::-1]*end.step+end.origin
    return sh.union_all(sh.box(*xy.T,*(xy+end.step).T))
def link_site(stage,s,t,witness=None):
    a=OLD/stage/s;b=NEW/stage/s
    need(not b.exists(),'no overwrite release')
    index=load(a/'ready.json');b.mkdir(parents=True)
    for f in a.iterdir():
        if not f.is_file()or f.name=='ready.json':continue
        shutil.copyfile(f,b/f.name)
        need(sha(f)==sha(b/f.name),'byte copy')
    for row in index['objects']:need(sha(b/(row['id']+'.npz'))==row['sha256'],'mesh consistency')
    if witness:
        index.update(original_terrain_sha=index['terrain_sha'],terrain_sha=t.version,terrain_recheck=str(witness),terrain_recheck_sha=sha(witness),
                     recheck_note='source geometry and historical decisions immutable; see attached replay on the live terrain')
    else:need(index['terrain_sha']==t.version,'unexpected terrain')
    save(b/'ready.json',index)
    print(stage,s,index['n'],bool(witness),flush=True)
def check_mesh(q,t0,t1,changes):
    a=closure(q,t0);b=closure(q,t1)
    need(identical(a,b) and b['worst']<=.001,('changed ground engagement',q['oid'],a,b))
    box=bbox(q)
    # footprint exactly projected downward, checks the occupied area including eaves
    v,f=q['v'],q['f'];down=normal(v,f)[:,2]<0
    xy=sh.union_all(sh.polygons(v[f[down],:2]))
    distance=xy.distance(changes)
    need(distance>0.,('changed terrain overlaps mesh',q['oid'],distance))
    return dict(id=q['oid'],distance_to_changed_cells=distance,closure=b,precision='32+64',unchanged=True)
def refresh_base(s,t0,t1,area):
    obj=inventory(s);rows=[]
    for k,q in obj.items():
        rows.append(check_mesh(q,t0,t1,area))
    h=scan(obj);need(not h['intersections'],'positive intersections')
    path=NEW/'contact'/(s+'_base.json')
    save(path,dict(site=s,old_terrain=t0.version,new_terrain=t1.version,changed_area_m2=area.area,objects=rows,
                   min_distance=min(r['distance_to_changed_cells']for r in rows),adjacency=h))
    link_site('base',s,t1,path)
def refresh_overlay(s,t0,t1,area):
    basis=inventory(s);overlay=inventory(s,OLD/'lod22')
    checks=[check_mesh(q,t0,t1,area)for k,q in overlay.items()]
    h=scan({**basis,**overlay});need(not h['intersections'],'positive intersections')
    data=load(OLD/'lod22'/s/'decisions.json')
    keys=set(r['id']for r in data['decisions']if r['replace'])
    need(keys==set(overlay),'roster')
    info=cache(s);reports=[]
    for row in data['decisions']:
        k=row['id'];q=basis[k]
        r=load(row['review']);need(sha(row['review'])==row['review_sha'],'unbound trial')
        x=fixed(q,t0,info);y=fixed(q,t1,info)
        need(identical(r['observations'],x['description'])and identical(x['description'],y['description']),('change of domain counts',k))
        need(all(np.array_equal(v,y['masks'][key])for key,v in x['masks'].items()),('change of point identity',k))
        b=shape_stats(q,y,y['old'])[0];need(identical(b,r['base']),('new baseline scores',k))
        tr=[]
        for trial in r['trials']:
            if not trial['generated']:continue
            f=trial['file'];need(sha(f)==trial['sha256'],'proposed bytes')
            g=read(f)
            p=footprint(g,y)
            need(identical(trial['foot'],p),('change in occupancy',k,trial['mode']))
            recalculated=decision(g,y,dict(trial,foot=p),b)
            for field in ('eligible','better','reasons'):need(recalculated[field]==trial[field],('eligibility',k,field))
            tr.append(dict(mode=trial['mode'],eligible=recalculated['eligible'],reasons=recalculated['reasons'],
                           road=p['added_ground']['road'],wet=p['added_ground']['wet']))
        reports.append(dict(id=k,replace=row['replace'],mode=row.get('mode'),point_masks_equal=True,checks=tr))
    path=NEW/'contact'/(s+'_lod22.json')
    save(path,dict(site=s,old_terrain=t0.version,new_terrain=t1.version,changed_area_m2=area.area,objects=checks,
                   min_distance=min(r['distance_to_changed_cells']for r in checks),adjacency=h,eligibility=reports,
                   scope='Repeated support and fixed point masks, occupancy and decision rules. Visibility is building-only, independent of changed terrain.'))
    link_site('lod22',s,t1,path)
def run(s):
    t0=Terrain(s);t1=Terrain(s,P/'terrain/final4h/out')
    for stage in ('base','lod22'):
        if (NEW/stage/s/'ready.json').exists():continue
        if t0.version==t1.version:
            link_site(stage,s,t1);continue
        impact=field_delta(t0,t1)
        print(s,stage,impact.area,flush=True)
        (refresh_base if stage=='base'else refresh_overlay)(s,t0,t1,impact)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
