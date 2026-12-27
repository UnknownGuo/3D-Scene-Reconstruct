"""Independent readback, intersection and final-scene visibility audit. No mutation of candidate files."""
from trials import *
from seat import closure
def radial(q):
    fit=q['meta']['fit']
    if not fit['kind'].startswith('repeat-cylinder'):return None
    fields={int(k):name for k,name in q['meta']['group_names'].items()if name.startswith('roof_vault')}
    f=q['f'][np.isin(q['groups'],np.array(list(fields)))]
    W,A,k,r,h,dt=fit['width'],fit['valleys'][0],fit['grade_axis'],fit['radius'],fit['height_at_mid'],fit['period']
    def check_rim(v):
        xx=v[f]
        samples=np.vstack([xx.reshape(-1,3),(xx+np.roll(xx,1,axis=1)).reshape(-1,3)*.5,xx.mean(1)])
        x,y=(samples[:,:2]@fit['rotation']-fit['origin']).T
        use=(y>=A-.00001)&(y<=fit['valleys'][-1]+.00001)
        d=np.mod(y-A,dt)-.5*dt
        z=(samples[:,2]-k*(x-.5*W)-h)/np.sqrt(1.+k*k)+r
        err=abs(np.hypot(d,z)-r)
        return dict(max_m=np.max(err[use]),samples=int(use.sum()),vertices_faces=len(f),beyond_1mm=int(np.sum(use&(err>.001))))
    return dict(f64=check_rim(q['v']),f32=check_rim(f32(q['v'])),radius=r,bays=len(fit['valleys'])-1,lights=fit.get('n_lights',0))
def accepted(q,c,t,old,final,review):
    k=q['oid'];v=q['v'];f=q['f']
    survey=dict(id=k,site=q['site'])
    for mode,cast in [('float64',lambda v:v),('float32',f32)]:
        x=check(cast(v),f)
        need(x['ok'] and not x['duplicate_positions'],('invalid mesh',mode,k,x))
        survey[mode]=x
    names=q['meta']['group_names']
    need(set(map(int,names))==set(np.unique(q['groups'])),'missing face group')
    precision,patch=coherent(q)
    declared=q['meta']['precision']
    # Refit directly on the exported segment labels, not the proposal tessellation.
    rows=[]
    for gid,name in names.items():
        if name.startswith('base'):continue
        idx=np.unique(f[q['groups']==int(gid)]);p=v[idx]
        err=[]
        for xyz in (p,f32(p)):
            y=xyz-xyz.mean(0);a=np.linalg.svd(y,full_matrices=False)[2][-1]
            err.append(float(np.max(abs(y@a))))
        rows.append(dict(group=name,n=len(p),f64=err[0],f32=err[1]))
    worst=max(max(x['f64'],x['f32'])for x in rows)
    need(worst<=.001,'nonplanar group')
    floor=closure(q,t);need(floor['worst']<=.001,'floating')
    survey.update(precision=precision,group_count=len(names),nonbase_groups=len(rows),max_deviation_m=worst,foot=floor,radial=radial(q))
    # The point/ray domain is built from the same upstream selection, not from the chosen mesh.
    M0=shape_stats(c['q'],c,c['old'])[0];m,ids,Q,d=shape_stats(q,c)
    # Some recovered shells are emitted by the source builder as float32.
    # The NPZ exchange widens their vertices to float64 without changing coordinates.
    # Reproduce the pre-export cross products at source precision, and keep both.
    match=m
    r32=review['winner']['measured']['roof_height']
    if any(abs(value-m['roof_height'][k])>1.e-9 for k,value in r32.items()):
        need(np.array_equal(v,v.astype('f4')),'coordinates are not exact singles')
        match=dict(m)
        match['roof_height']=shape_stats(dict(q,v=v.astype('f4')),c,(ids,Q,d))[0]['roof_height']
        survey.update(input_precision='float32 before exchange',source_height=match['roof_height'],double_height=m['roof_height'])
    for key in M0:
        for h in M0[key]:
            need(np.isclose(review['base'][key][h],M0[key][h],rtol=0,atol=1.e-9),('old point statistic',h,k))
            need(np.isclose(review['winner']['measured'][key][h],match[key][h],rtol=0,atol=1.e-9),('new point statistic',h,k))
    tmp=dict(q,meta=dict(q['meta']));surface=proven_faces(tmp,c,ids,Q,d)
    need(np.array_equal(q['evidence'],tmp['evidence']),'evidence replay')
    reference(c,old)
    first=stats(c,q)
    need(first['totals']==review['winner']['rays']['totals'],('ray replay',k))
    # A simultaneous geometry update may alter the nearest neighbor. Recheck the individual intervention
    # while holding the newly selected neighboring meshes fixed. Report both distributions.
    reference(c,final)
    updated=stats(c,q)
    consequence=footprint(q,c)
    survey.update(old_neighbors=first['totals'],final_neighbors=updated['totals'],new_blocks=updated['new_blocks'],
                   old_blocks=first['new_blocks'],measurement=m,before=M0,source=surface,occupied=consequence)
    return survey
def check_site(s,src,dst):
    out=dst/s;out.mkdir(exist_ok=False,parents=True)
    t=Terrain(s);all0=inventory(s);picks=inventory(s,src);final={**all0,**picks}
    before=scan(all0);after=scan(final)
    need(not before['intersections'] and not after['intersections'],'cross-object volume')
    meta=load(src/s/'ready.json');need(meta['terrain_sha']==t.version,'terrain change')
    path=src/s/'decisions.json';need(sha(path)==meta['decision_sha'],'changed decisions')
    decisions=load(path)['decisions']
    need(set(x['id']for x in decisions)=={k for k,q in all0.items()if q['kind']=='building'},'all registered buildings')
    need(set(x['id']for x in decisions if x['replace'])==set(picks),'selected objects')
    data=[];info=cache(s)
    for row in decisions:
        k=row['id'];need(sha(row['review'])==row['review_sha'],'review changed')
        r=load(row['review']);need(sha(BASE/s/(k+'.npz'))==r['base_sha'],'base change')
        summary=dict(site=s,id=k,adopted=row['replace'],n_candidates=len(row['trials']),n_generated=sum(t['generated']for t in row['trials']),reasons=row['reasons'])
        if k in picks:
            p=picks[k];selected=next(x for x in r['trials']if x['mode']==row['mode']);r['winner']=selected
            c=fixed(all0[k],t,info)
            proof=accepted(p,c,t,all0,final,r)
            save(out/(k+'.json'),proof)
            a=proof['before'];b=proof['measurement'];z=proof['old_neighbors']['all'];zz=proof['final_neighbors']['all']
            summary.update(method=row['method'],mode=row['mode'],sha256=sha(src/s/(k+'.npz')),n_group=proof['group_count'],max_m=proof['max_deviation_m'],
               footprint_change=proof['occupied']['added']-proof['occupied']['retracted'],observed=proof['source']['observed'],inferred=proof['source']['inferred'],
               n_valid=z['valid'],n_old30=z['old_near'],n_new30=z['new_near'],n_oldfree=z['old_free'],n_newfree=z['new_free'],
               n_dropped=z['old_near_lost'],n_gained=z['new_near_gained'],released=z['released'],removed=z['correctly_removed'],
               other_loss=z['other_newly_blocked'],n_old30_final=zz['old_near'],n_new30_final=zz['new_near'],
               severe_original=proof['old_blocks']['serious'],severe_final=proof['new_blocks']['serious'])
            for key in ('overall','roof','roof_with_cues','wall','vertical_including_roof_units','roof_height'):
                summary.update({key+'_n':a[key]['n']})
                for m in ('med','p90','mean_clipped_1m'):
                    summary[key+'_old_'+m]=a[key].get(m);summary[key+'_new_'+m]=b[key].get(m)
        data.append(summary)
    records(out/'all.csv',data);save(out/'ready.json',dict(site=s,selected=len(picks),before=before,after=after,rows=data))
    print(s,len(data),len(picks),'joint serious',[(h['id'],h['severe_final'])for h in data if h.get('severe_final')],'radial check pending')
if __name__=='__main__':
    root,dst,*sites=sys.argv[1:]
    for s in sites:check_site(s,M/root,M/dst)
