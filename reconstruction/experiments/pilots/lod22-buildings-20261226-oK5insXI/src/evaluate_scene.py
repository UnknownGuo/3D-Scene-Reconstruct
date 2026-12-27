"""Multi-view audit on original registered development depth. Reusing a crop does not make it an independent test."""
from registered import *
from audit import bundles,tris,clip_pairs
import perimeter,footprints,hypothesis,coverage
import time,traceback
def build_alternative(c,q,d,rows,cams,extra=(),existing=False):
    # Already registered pilot proposals go through the identical assembly and verification again.
    if c['clipped'] or q['method']=='parallel' or c['covered']<.52 or len([r for r in rows if r['role']=='primary'])<2:
        return None,dict(status='not_applicable')
    if any(r in q['reasons']for r in ['family_unstable','validation_error']) or not q['mesh_complete']:
        return None,dict(status='insufficient_stability')
    P=sh.from_geojson(c['roof']);R=load(d/'fit.json')
    if not P.is_valid or P.interiors or min(R['T']['extent'])<2.5 or P.area>2800.:
        return None,dict(status='out_of_range')
    import profiles as pr
    X,tree,_=pr.dataset()
    dims=np.asarray(R['T']['extent']);radius=np.clip(dims.min()*.38,2.,4.5)
    bb=np.asarray(P.bounds).reshape(2,2);ctr=bb.mean(0)
    ii=tree.query_ball_point(ctr,np.linalg.norm(bb[1]-ctr)+radius+1.15)
    G=perimeter.grid(c,{},R,points=X[ii],frame_rows=rows)
    if G['support'].sum()<.32*P.area/G['d']**2:
        return None,dict(status='insufficient_support')
    try:
        Q,W,r=footprints.calc(c,R,G,extra,existing)
    except (ValueError,IndexError,sh.errors.GEOSException)as e:
        return None,dict(status='outline_guard',reason=str(e)[:165])
    save(d/'outline.json',r)
    comparison=coverage.compare(c,R,rows,P,Q,G=G)
    delta={key:q['candidate']['balanced']-q['fixed']['balanced'] for key,q in comparison.items()}
    check=dict(method='registered support and bounded neighbouring eave hypothesis',score_delta=delta,evidence=comparison)
    if (r['iou_to_control']<.48 or r['iou_to_control']>.993 or r['neighboring_footprint_overlap']>1.e-7 or Q.area/P.area>1.60):
        return None,dict(**check,status='disputed_partition')
    if (delta['primary']<=0 or delta['review']<0 or not any(q['role']=='review'for q in rows)):
        return None,dict(**check,status='inconsistent_extent')
    cams.need_rgb=True
    try:
        roof,wall,detail=hypothesis.propose(c,R,r,G,rows=rows)
    except (ValueError,KeyError,IndexError,sh.errors.GEOSException)as e:
        return None,dict(**check,status='geometry_guard',reason=str(e)[:165])
    finally:cams.need_rgb=False
    np.savez_compressed(d/'proposal.npz',roof_v=roof[0],roof_f=roof[1],roof_tag=roof[2],wall_v=wall[0],wall_f=wall[1],wall_tag=wall[2])
    save(d/'proposal.json',detail)
    return fuse([wall[:2],roof[:2]]),dict(**check,status='testable')
def eval_one(c,q,old,cams):
    k=c['target'];d=Path('objects')/k
    result=dict(target=k,kind=c['category'],old_profile=c['old_profile'],pilot=c.get('pilot'),registration=c['registered'],n=c['n'],
        issues=q['issues'].copy(),reasons=q['reasons'].copy(),action='preserve',alt=None)
    if c['category']!='building':return result
    rows=cams.rows(c)
    result.update(views=dict(Counter(r['role'] for r in rows)))
    if not rows:
        result['reasons'].append('no_registered_views')
        return result
    models=dict(coarse=old_parts(old,k))
    if q['mesh_complete']:
        a=np.load(d/'geometry.npz');models['main']=trial_parts(a)
        if 'extra_v'in a:models['enabled']=fuse([models['main'],(a['extra_v'],a['extra_f'])])
        candidate,note=build_alternative(c,q,d,rows,cams)
        result['boundary']=note
        if candidate is not None:models['boundary']=candidate
    summary=sample_views(c,models,rows,d)
    result['depth']=summary
    if not q['fit_complete'] or not q['mesh_complete']:return result
    nvalid=all(summary[r] and summary[r]['coarse']['n'] and summary[r]['coarse']['nonempty']>0 for r in ['primary','review'])
    if not nvalid:result['reasons'].append('insufficient_camera_votes')
    def gain(key):
        return nvalid and all(summary[r][key]['pct30']>=summary[r]['coarse']['pct30']for r in ['primary','review'])
    if not gain('main'):result['reasons'].append('registered_depth_regression')
    if not result['reasons'] and not result['issues']:result['action']='replace'
    # Passing an alternate does not promote it. Keep it outside the main model and EM views.
    if 'boundary'in models and gain('boundary') and result['boundary']['score_delta']['review']>=0:
        result['alt']='boundary'
    elif 'enabled'in models and result['action']=='replace' and gain('enabled'):
        result['alt']='modules'
    elif result['action']=='preserve' and gain('main')and not result['issues'] and not any(
         r in result['reasons']for r in ('boundary_clipped','validation_error','family_unstable','low_coverage','no_p90_gain')):
        if q['old']['p90']-q['main']['p90']>=.035 and q['old']['median']>=q['main']['median']:
            result['alt']='same_boundary'
    # Preserve all candidate scores including those rejected by deployment checks.
    return result
def main(redo):
    inv=load('inventory.json');fit=load('transfer.json');bound=load('scene.json')
    cams=Cameras();old=bundles(src(bound['coarse']));rows={}
    for k,c in inv.items():
        d=Path('objects')/k;f=d/'review.json'
        if f.exists() and 'all'not in redo and k not in redo:rows[k]=load(f);continue
        t=time.time()
        try:r=eval_one(c,fit[k],old,cams)
        except Exception as e:
            traceback.print_exc()
            r=dict(target=k,kind=c['category'],issues=fit[k]['issues']+['view_exception: '+repr(e)[:180]],
                reasons=fit[k]['reasons']+['failed_review'],action='preserve',alt=None)
        r['elapsed_s']=time.time()-t;rows[k]=r;save(f,r)
        print(k,r['action'],r['alt'],r.get('boundary',{}).get('status','-'),r['issues'][:1],'%.1fs'%r['elapsed_s'],flush=True)
    save('review.json',rows)
    prev=load('consumed.json') if Path('consumed.json').exists()else {}
    for n,v in cams.receipts.items():prev.setdefault(n,{}).update(v)
    save('consumed.json',prev)
    print('REVIEWED',len(rows),Counter(q['action']for q in rows.values()),Counter(q['alt']for q in rows.values()),'issues',sum(bool(r['issues'])for r in rows.values()))
if __name__=='__main__':main(sys.argv[1:])
