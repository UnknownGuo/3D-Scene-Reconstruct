"""Build a recessed ground storey with separate editable, ground-contact columns.
Unsigned facade illumination patterns remain diagnostic unless positive depth agrees."""
from topology_base import *
from extent_trial import as_model
from meshcraft import Shell
from rhythm import local,back
from shapely.ops import split
import registered as rg,scene,structure,hypothesis,regular_mesh as rm
import time,traceback

def plane(w,z):
    return lambda x:np.full(len(x),z)
def extrude(q,cap,c):
    p,e=hypothesis.underside(q,cap,c['base'],merge_nearby=.0001)
    s=Shell();s.put(tri(p),23);s.face(q,plane(q,cap),24)
    return s.make(),e
def make(c,T,Q,w,model,obs):
    W=sh.orient_polygons(w);S=Shell();R=model['shape']
    need(W.is_valid and not W.interiors and Q.buffer(-.012).covers(W),'unsupported fascia or opening')
    span,depth=T['extent'];line=obs['inset'];postx=np.asarray(obs['posts'])
    coord=local(T,sh.get_coordinates(W))
    need(np.ptp(postx)>.61*np.ptp(coord[:,0]) and np.ptp(postx)<1.05*np.ptp(coord[:,0]),'inconsistent facade length')
    width=np.clip(np.median(obs['widths']),.22,.43)
    center=max(line,float(coord[:,1].min()+width/2+.045))
    need(abs(center-line)<.35,'column projection off plane')
    cut=center+obs['depth_inferred']
    line=sh.LineString(back(T,np.array([[-4.,cut],[span+4.,cut]])))
    parts=list(sh.get_parts(split(W,line)))
    need(len(parts)==2,'complex frontage')
    front,rear=sorted(parts,key=lambda p:local(T,np.array(p.centroid.coords))[0,1])
    rear=sh.orient_polygons(rear)
    need(.05<front.area/W.area<.43 and rear.is_valid,'unbounded recess')
    ring=sh.orient_polygons(front.union(rear))
    need(ring.symmetric_difference(W).area<.0001,'upper wall change')
    pieces=hypothesis.faces(structure.structure_lines(R),Q)
    upper=float(structure.predict(R,sh.get_coordinates(pieces)).min()-.17)
    cap=c['base']+obs['height_inferred'];need(upper>=cap+.58,'no upper facade')
    lower,foot=hypothesis.underside(rear,cap,c['base'],merge_nearby=.0001)
    S.put(tri(lower),lower[2]);S.face(front,plane(front,cap),5,True)
    pts=sh.get_coordinates(ring.exterior)
    for a,b in zip(pts,pts[1:]):S.panel(np.r_[a,cap],np.r_[b,cap],np.r_[b,upper],np.r_[a,upper],6)
    roof=rm.build(Q,ring,model,upper);body=S.make();solid(body,roof)
    items=dict(wall=body,roof=roof);locations=[]
    for i,px in enumerate(postx):
        poly=sh.box(px-width*.5,center-width*.5,px+width*.5,center+width*.5)
        region=sh.orient_polygons(sh.Polygon(back(T,sh.get_coordinates(poly))))
        need(front.buffer(-.006).contains(region),'post would be unsupported')
        g,e=extrude(region,cap-.0006,c)
        items['post%02d'%i]=g
        locations.append(dict(plan=sh.to_geojson(region),foot=e))
    return items,dict(floor=foot,posts=locations,upper=sh.to_geojson(ring),lower=sh.to_geojson(rear),opening=sh.to_geojson(front),gross_m2=front.area,
        net_m2=front.area-len(locations)*width**2,width_m=float(width),column_center_inset=center,soffit_z=cap,nominal_height=cap-c['base'],inferred_depth=cut-center,
        evidence='single-view image contrast or stronger with a high return, width from median projection, underside and depth inferred, not measured')
def run():
    site=os.environ['SITE'];validate_checkpoint(site);source=P2/'analysis/entry'/site
    task=load(source/'checks.json')
    dest=P2/'proposals/entry'/site;dest.mkdir(exist_ok=True,parents=True)
    inv=load('inventory.json');rows,sets,sc=scene11(site,bundles('.'))
    if not rows:return
    cams=rg.Cameras()
    for k,lst in task.items():
        for row in sorted([f for f in lst if f['trial']],key=lambda f:-f['proposed']['rank']):
            out=dest/(k+'-%d'%row['side']);out.mkdir(exist_ok=True)
            m=dict(site=site,id=k,face=row['side'],photo=str((source/k/('face-%d.jpg'%row['side'])).relative_to(P2)),status='unavailable',observed=row['proposed'],evidence='inferred')
            try:
                origin=P2/'extent'/site/k
                need((origin/'outline.json').is_file(),'no supported outline available')
                a=load(origin/'outline.json');c=inv[k]
                Q,w=map(sh.from_geojson,(a['roof'],a['wall']))
                need(a['intersection_direct_road']==0 and a['neighboring_footprint_overlap']<1.e-7,'invalid base')
                R=load(Path('objects',k,'fit.json'))
                items,info=make(c,row['T'],Q,w,as_model(R),row['proposed'])
                items=save_parts(out,items)
                check=check_geometry(items)
                save(out/'mesh.json',dict(check=check,source=info,shape=R,outline=a))
                blocked=[]
                if not m['observed']['strong_opening']:blocked.append('unconfirmed_opening')
                if not check['regular']:blocked.append('not_regular')
                hits=sc.contacts(k,tris_of(items))
                if hits:blocked.append('contacts')
                prop={'recess':items}
                if (origin/'linked'/'geometry.npz').exists():prop['solid']=read_parts(origin/'linked')
                ray=cameras(c,sets[k],prop,cams,cams.rows(c),out)
                eval0=compare_to(ray['recess'],selected_inputs(site,k),rows[k]['high_group']=='high')
                if not eval0['passed']:blocked.append('depth')
                if 'solid'not in ray:blocked.append('no_paired_control')
                else:
                    change={role:{str(h):ray['recess'][role]['within'+str(h)]-ray['solid'][role]['within'+str(h)]for h in CUTS} for role in ROLES}
                    m['versus_sealed']=change
                    if min(v for z in change.values()for v in z.values())<0:blocked.append('worse_than_closed')
                m.update(artifact=str(out.relative_to(P2)),status='diagnostic' if blocked else 'eligible_for_review',issues=blocked,contacts=hits,comparisons=eval0,depth=ray,geometry=info)
            except (ValueError,KeyError,IndexError,sh.errors.GEOSException) as exc:
                if 'parent view mismatch' in str(exc) or 'denominator' in str(exc) or 'rays changed' in str(exc):raise
                m.update(error=str(exc));(out/'trace.txt').write_text(traceback.format_exc())
            save(out/'result.json',m);print(site,k,row['side'],m['status'],m.get('error'),m.get('issues'),m.get('versus_sealed'),flush=True)
    save(dest/'receipts.json',cams.receipts)
if __name__=='__main__':run()
