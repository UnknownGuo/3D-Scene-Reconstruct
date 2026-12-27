"""Independent B060 checks on both sides of the weld. Inferred geometry only."""
from trials import *
from shapely import Polygon
def cross_mesh(m,z):
    a=m.slice(float(z));groups=a.decompose()
    polygons=[sh.union_all([Polygon(x)for x in g.to_polygons()])for g in groups]
    polygons.sort(key=lambda p:-p.area)
    return a,polygons
def run(site='village_farm',k='B060'):
    src=M/'seated4'/'base'/site/(k+'.npz');q=read(src)
    postn=sum(x['role']=='post'for x in q['meta']['parts'])
    boxes=np.array([[v.min(0),v.max(0)]for v,f in split(q['v'],q['f'])])
    sizes=boxes[:,1]-boxes[:,0];pillars=(sizes[:,2]>1.0)&(sizes[:,:2].max(1)<1.)
    need(postn==3 and int(pillars.sum())==postn,'pillar detection')
    zmin=max(boxes[pillars,0,2]);zmax=min(boxes[pillars,1,2])
    heights=np.linspace(zmin+.15,zmax-.08,15)
    out=dict(site=site,id=k,posts=postn,from_sha=sha(src),source_components=len(boxes),max_common_extent_z=[zmin,zmax],scope='section geometry, not measured passage height above street',cases=[])
    for fmt,caster in [('float64',lambda v:v),('float32',f32)]:
        ref=solid(caster(q['v']),q['f'])
        for stage in ('base','lod22'):
            p=M/'final4h'/stage/site/(k+'.npz');a=read(p);r=solid(caster(a['v']),a['f'])
            need(len(split(a['v'],a['f']))==1,'weld')
            rows=[]
            for z in heights:
                source,g0=cross_mesh(ref,z);target,g1=cross_mesh(r,z)
                need(len(g0)==len(g1)==postn+1,'number of ground bodies')
                posts=sorted(g1[1:],key=lambda body:body.centroid.x)
                gap=min(i.distance(j)for i,j in zip(posts[:-1],posts[1:]))
                rows.append(dict(z=z,n_post=len(posts),n_wall=1,difference_m2=(source-target).area()+(target-source).area(),
                                 center_xy=[p.centroid.coords[0]for p in posts],net_area_m2=target.area(),
                                 nearest_post_post_m=gap,nearest_wall_m=min(p.distance(g1[0])for p in posts)))
            case=dict(mode=fmt,stage=stage,geometry_sha=sha(p),mesh_components=1,sections=rows,weld=a['meta']['weld'],
                      max_delta_m2=max(u['difference_m2']for u in rows),min_gap_m=min(u['nearest_post_post_m']for u in rows))
            out['cases'].append(case)
            print(stage,fmt,zmin,zmax,case['max_delta_m2'],case['min_gap_m'])
    save(M/'final4h/contact/passage.json',out)
if __name__=='__main__':run()
