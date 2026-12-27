"""Reconstruct the supported outline without changing the roof parameters.
Compare a linked roof experiment separately. Never modify the original cameras."""
from topology_base import *
import registered as rg,views,perimeter,footprints,hypothesis,coverage,profiles,scene
import structure,regular_mesh as rm,regular_roof
from roofplanes import normalized
from rhythm import local
import time,traceback
def as_model(R):
    return dict(shape=R,low=None,boxes=[],unknown=[])
def fixed_field(c,row,old,Q):
    k=c['target'];P=sh.from_geojson(c['roof']);t=tri(old['roof']);vertices=t[upward(t)].reshape(-1,3)
    if row['inspect11']:
        z=load(W/row['evidence']/'full_model.json')
        need('boxes'in z and not z['low'],'moved multi-piece support')
        need(all(Q.buffer(-.007).contains(sh.from_geojson(q['foot']))for q in z['boxes']),'cut intersects supported feature')
        need(len(old)==2,'additional mounted structures')
        field=z
    elif row['main01_prior']:
        field=as_model(load(Path('objects')/k/'fit.json'))
    else:
        ridge=scene.data(c['site'])[5][k].get('ridge')
        if np.ptp(vertices[:,2])<.0002:
            R=normalized(P,axes(P))
            field=as_model(dict(T=R,kind='deck',planes=[[0.,0.,float(np.median(vertices[:,2]))]],center=np.array(R['extent'])*.5))
        elif ridge is not None:
            norm=np.array(ridge['normal']);p=ridge['slope'];peak=ridge['peak'];offset=ridge['offset']
            T=normalized(P,np.column_stack([[norm[1],-norm[0]],norm]))
            line=[np.r_[sign*p*norm,peak-sign*offset*p] for sign in (1.,-1.)]
            field=as_model(dict(T=T,kind='gable',planes=line,center=T['extent']*.5))
        else:raise ValueError('no exact representation of current roof')
    # Confirm the fixed projection on every upward triangle centroid and
    # independent interior probes. Exclude vertical seams from these tests.
    U=np.load(Path('objects')/k/'samples.npz')['U'];mids=t[upward(t)].mean(1)
    X=np.vstack([U[:,:2],mids[:,:2]])
    z=roofs_at(t,X);keep=np.isfinite(z)
    need(keep.mean()>.995,'parent coverage')
    delta=abs(z[keep]-regular_roof.predict(field,X[keep]))
    need(delta.max(initial=0.)<.001,'fixed projection does not reproduce the parent')
    return field,dict(samples=int(keep.sum()),max_difference_m=float(delta.max(initial=0.)))
def outline(c,R,rows,inv):
    P=sh.from_geojson(c['roof']);d=Path('objects',c['target'])
    if c['clipped']or c['covered']<=.52:raise ValueError('incomplete envelope')
    if R['kind']not in ('deck','hip','gable','shed'):raise ValueError('multishell needs larger support')
    if len([r for r in rows if r['role']=='primary'])<2 or not any(r['role']=='review'for r in rows):raise ValueError('missing camera group')
    if P.area>2800 or min(R['T']['extent'])<2.5 or P.interiors:raise ValueError('scale or courtyard guard')
    # Never infer an outline at the cost of a large validated roof level.
    if load(d/'fit_report.json')['mesh_complete'] is not True:raise ValueError('unsupported reference shell')
    X,tr,_=profiles.dataset()
    dim=np.asarray(R['T']['extent']);pad=np.clip(dim.min()*.38,2.,4.5)
    bb=np.asarray(P.bounds).reshape(2,2);ctr=bb.mean(0)
    ix=tr.query_ball_point(ctr,np.linalg.norm(bb[1]-ctr)+pad+1.15)
    G=perimeter.grid(c,{},R,points=X[ix],frame_rows=rows)
    need(G['support'].sum()>=.32*P.area/G['d']**2,'insufficient roof support')
    Q,w,record=footprints.calc(c,R,G,(),False)
    paired=coverage.compare(c,R,rows,P,Q,G=G)
    score={key:u['candidate']['balanced']-u['fixed']['balanced'] for key,u in paired.items()}
    record.update(evidence=paired,delta=score)
    return Q,w,record
def assembly(c,Q,w,m):
    # The eave and break geometry are frozen. Only the domain and supporting wall move.
    R=m['shape'];pieces=hypothesis.faces(structure.structure_lines(R),Q)
    h=float(structure.predict(R,sh.get_coordinates(pieces)).min()-.17)
    need(h>c['base']+1.43,'clearance')
    roof=rm.build(Q,w,m,h)
    try:
        wall,foot=hypothesis.underside(w,h,c['base'])
        solid(wall,roof)
    except (ValueError,IndexError,KeyError):
        wall,foot=hypothesis.underside(w,h,c['base'],merge_nearby=.0001)
    return dict(wall=wall,roof=roof),foot
def evaluate(c,r,base,scene11,cams,d,result,inv,outline_fn=outline):
    k=c['target'];s=c['site'];P=sh.from_geojson(c['roof'])
    obj=Path('objects',k);R=load(obj/'fit.json')
    if c['clipped']or c['covered']<=.52:raise ValueError('incomplete envelope')
    rows=cams.rows(c)
    Q,w,q=outline_fn(c,R,rows,inv)
    save(d/'outline.json',q)
    result.update(iou=q['iou_to_control'],lost=q['lost_m2'],added=q['gained_m2'],extent_delta=q['delta'],road=q['intersection_direct_road'])
    need(.48<=q['iou_to_control']<=.993 and Q.area/P.area<=1.60,'extent instability')
    need(q['neighboring_footprint_overlap']<=1.e-7 and q['intersection_direct_road']==0,'neighbour or direct road')
    need(q['delta']['primary']>0 and q['delta']['review']>=0,'camera extent disagreement')
    # No unseen sample is allowed to define the alternative. Unknown cells
    # don't count for either outline in the balanced vote.
    need(q['proposal']['compatible']>0,'no visible roof')
    candidates={};result['status']='proposed'
    for name in ['fixed','linked']:
        entry=result['variants'][name]={}
        try:
            if name=='fixed':m,rec=fixed_field(c,r,base,Q)
            else:
                if r['inspect11']:raise ValueError('already using the phase-one fitted roof')
                # Same existing plane fit, unchanged parameters. Isolate the
                # contribution of activating the earlier roof from its outline.
                if r['trial_status']=='measured':
                    fld=load(W/r['evidence']/'full_model.json')
                    if 'boxes'not in fld or fld['low']:raise ValueError('unsupported alternate for a segmented roof')
                    if any(not Q.buffer(-.007).contains(sh.from_geojson(v['foot'])) for v in fld['boxes']):raise ValueError('would cut supported feature')
                    m=fld
                else:m=as_model(R)
                rec=dict(source='unchanged existing fit, newly activated model',refit=False)
            items,foot=assembly(c,Q,w,m)
            target=d/name;items=save_parts(target,items)
            save(target/'source.json',dict(model=m,foot=foot,origin=rec,polygon=q['roof'],wall=q['wall'],status='inferred'))
            check=check_geometry(items);save(target/'mesh_check.json',check)
            hits=scene11.contacts(k,tris_of(items))
            entry.update(regular=check['regular'],contacts=hits,origin=rec,artifact=str(target.relative_to(P2)))
            candidates[name]=items
        except (ValueError,KeyError,IndexError,sh.errors.GEOSException)as exc:
            entry.update(status='unavailable',error=str(exc)[:240])
    need(candidates,'no constructible proposal')
    views0=cameras(c,base,candidates,cams,rows,d)
    for name,items in candidates.items():
        rec=result['variants'][name]
        tests=compare_to(views0[name],selected_inputs(s,k),r['high_group']=='high')
        reasons=[]
        if not tests['passed']:reasons.append('depth')
        if not rec['regular']:reasons.append('irregular')
        if rec['contacts']:reasons.append('contacts')
        if k in load('buildings.json')and load('buildings.json')[k].get('status')!='joined':reasons.append('inherited_footing')
        # A changed support must be observed on both its new footprint and
        # original ray denominator. Measured boundary is not an R2/R7 waiver.
        if not any(z>0 for key,z in tests['delta_counts'].items()if 'review11'in key):reasons.append('no_depth_gain')
        rec.update(status='blocked'if reasons else 'review',depth=views0[name],check=tests,reason=reasons)
    ok=[name for name in ['fixed','linked']if result['variants'][name].get('status')=='review']
    result.update(status='eligible_for_review' if ok else 'blocked',choice=ok[0] if ok else None)
def run(dest,names):
    site=os.environ['SITE'];validate_checkpoint(site)
    db=bundles('.');rows,base,sc=scene11(site,db)
    inv=load('inventory.json');cams=rg.Cameras()
    path=dest/site;path.mkdir(exist_ok=True,parents=True)
    for k,r in rows.items():
        if names and k not in names:continue
        d=path/k;d.mkdir(exist_ok=True)
        if (d/'result.json').exists():continue
        result=dict(site=site,id=k,status='not_applicable',prior_boundary=r['old_candidate']=='boundary',variants={},choice=None,protected=r['high_group']=='high')
        t=time.monotonic()
        try:evaluate(inv[k],r,base[k],sc,cams,d,result,inv)
        except (ValueError,KeyError,sh.errors.GEOSException,IndexError)as exc:
            result['why']=str(exc)[:200]
            if 'parent view mismatch' in str(exc) or 'denominator' in str(exc) or 'rays changed' in str(exc):raise
            (d/'trace.txt').write_text(traceback.format_exc())
        result['elapsed']=time.monotonic()-t
        print(site,k,result['status'],result.get('choice'),result.get('why',''),round(result['elapsed'],1),flush=True)
        save(d/'result.json',result)
    save(path/'consumed.json',cams.receipts)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
