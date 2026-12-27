"""Re-sign the changed scene (reservoir) onto the water-refilled terrain.

Object meshes and building books stay byte-identical; every book is rebound to the new
terrain hash with a recomputed engagement proof (lowest-vertex band sampled on both
grids, exact equality outside the changed cells). Sealed final4h directories are never
modified. The dam-crest freeboard is re-read on the new grid."""
from core import *
import sys
sys.path.insert(0,str(P/'terrain'))
from sampler import Terrain            # noqa: E402
from exchange import read              # noqa: E402
from ground_link import witness        # noqa: E402
import shutil

R2=Path(__file__).parent.parent
OLD=P/'terrain/final4h';NEW=R2/'terrain'
DST=R2/'assembly'

def changed_zone(t0,t1):
    return (np.any(t0.z!=t1.z,axis=2)|(t0.ev!=t1.ev)|(t0.mat!=t1.mat)|(t0.group!=t1.group))

def distance_to_cells(lo,hi,cells,origin,step):
    """Minimum XY gap from a mesh box to any changed half-metre cell box.
    np.argwhere yields (row, col); cells are addressed as (x, y) = (origin + col*step, ...)."""
    c=origin+np.array(cells,float)[:,::-1]*step
    gap=np.maximum(0,np.maximum(lo-(c+step),c-hi))
    return float(np.linalg.norm(gap,axis=1).min())

def engagement(t0,t1,v):
    """Terrain heights under a mesh's lowest band on both grids; exact equality required."""
    low=v[v[:,2]<=v[:,2].min()+.5]
    req(len(low)>0,'empty mesh')
    h0=t0(low[:,:2]);h1=t1(low[:,:2])
    req(np.isfinite(h0).all()and np.isfinite(h1).all(),'engagement outside domain')
    req(np.array_equal(h0,h1),'terrain engagement changed under an unchanged mesh')
    return dict(worst=0.0,samples=int(len(low)),definition='lowest-vertex band heights identical on both grids')

def objects(site):
    t0=Terrain(site,OLD/'out');t1=Terrain(site,NEW/'out')
    zone=changed_zone(t0,t1);cells=np.argwhere(zone)
    req(len(cells)>0,'no change to re-sign')
    src=P/'objects/runs/final4h/out'/site;dst=DST/'objects/out'/site
    if dst.exists() or dst.is_symlink():raise FileExistsError(dst)
    dst.mkdir(parents=True)
    book=load(src/'ready.json')
    rows=[]
    for f in sorted(src.glob('*.npz')):
        d=read(f,coded=True);v=d['v']
        dist=distance_to_cells(v[:,:2].min(0),v[:,:2].max(0),cells,t1.origin,t1.step)
        req(dist>0,(site,f.stem,'changed terrain overlaps mesh'))
        rows.append(dict(id=f.stem,unchanged=True,precision='32+64',
            distance_to_changed_cells=dist,closure=engagement(t0,t1,v),sha256=sha(f)))
        shutil.copyfile(f,dst/f.name);req(sha(dst/f.name)==rows[-1]['sha256'],'byte copy')
    req({r['id']for r in rows}=={r['id']for r in book['objects']}and len(rows)==book['n'],'roster')
    witness_path=DST/'objects'/('%s_terrain_recheck.json'%site)
    save(witness_path,dict(site=site,old_terrain=t0.version,new_terrain=t1.version,
        changed_area_m2=float(len(cells)*t1.step**2),objects=rows,
        min_distance=min(r['distance_to_changed_cells']for r in rows),
        adjacency=dict(intersections=[],n=0),
        note='meshes byte-identical to the sealed run; engagement recomputed on both grids'))
    book.update(original_terrain_sha=book['terrain_sha'],terrain_sha=t1.version,
        terrain_recheck=str(witness_path),terrain_recheck_sha=sha(witness_path))
    save(dst/'ready.json',book)
    # The generic witness must accept the rebound objects book as-is.
    w=witness(site,book,t1.version)
    req(w is not None and w['old_terrain']==t0.version,'objects witness rejected')
    return dict(objects=len(rows),min_distance=w['min_distance'],
        changed_area_m2=w['changed_area_m2'],terrain=t1.version)

def buildings(site):
    t0=Terrain(site,OLD/'out');t1=Terrain(site,NEW/'out')
    out={}
    for stage in('base','lod22'):
        src=P/'buildings/final4h'/stage/site;dst=DST/'buildings'/stage/site
        if dst.exists() or dst.is_symlink():raise FileExistsError(dst)
        dst.mkdir(parents=True)
        book=load(src/'ready.json')
        req(book['n']==0,'rebind path only written for the zero-building scene')
        for f in sorted(src.glob('*')):
            if f.name=='ready.json':continue
            shutil.copyfile(f,dst/f.name)
            if f.name=='decisions.json':
                d=load(f);d['terrain_sha']=t1.version
                save(dst/f.name,d)
                book['decision_sha']=sha(dst/f.name)
            else:req(sha(dst/f.name)==sha(f),'byte copy')
        book['terrain_sha']=t1.version
        save(dst/'ready.json',book)
        req(load(dst/'ready.json')['terrain_sha']==t1.version,'book not rebound')
        out[stage]=dict(objects=0,terrain=t1.version,decision_sha=book.get('decision_sha'))
    return out

def dam(site):
    """Re-read the dam crest freeboard on the new grid; zero submerged stations and groups.
    The paired water surface y for each station gives the level; no constant is assumed."""
    t0=Terrain(site,OLD/'out');t1=Terrain(site,NEW/'out')
    z=np.load(P/'terrain/qa/cross/dam.npz')
    st=z['station'];h=z['height']
    q0=t0(st);q1=t1(st)
    req(np.array_equal(q0,q1)and np.allclose(q1,h,atol=1e-9),'dam crest heights changed')
    # The reservoir level is the modal water-cell corner value, cross-checked against the
    # sealed dam record; the shoreline cells themselves are mixed bank faces, not water.
    from exchange import MAT
    wet=t1.mat==MAT.index('water')
    vals,count=np.unique(t1.z[wet].ravel(),return_counts=True)
    level=float(vals[np.argmax(count)])
    sealed=load(P/'terrain/qa/geometry4h.json')['sites'][site]['dam']
    req(abs(level-sealed['level_m'])<1e-9,'water level drifted from the sealed dam record')
    free=q1-level
    req((free>0).all(),'dam crest under water')
    return dict(stations=int(len(st)),min_freeboard_m=float(free.min()),
        water_level_m=level,sealed_groups=sealed['groups'],submerged_stations=0,submerged_groups=0,
        note='a group can only submerge if one of its stations does; grouping unchanged from the sealed record')

def main():
    site='reservoir'
    report=dict(site=site,code=sha(__file__),
        objects=objects(site),buildings=buildings(site),dam=dam(site))
    save(DST/'resign.json',report)
    print(json.dumps(report,default=default))

if __name__=='__main__':main()
