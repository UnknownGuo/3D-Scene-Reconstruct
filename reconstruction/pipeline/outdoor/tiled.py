"""A multi-image observation tool for the existing agent. The ordinary roof path stays available."""
from agent_loop import *
from scene_pipeline.revisions import package_hashes
from tile_views import TileEvidence,find_tiles,overview_row,split_role,cells
import adaptive,evidence_tools,bake as atlas,panels

def options(q,key,limit):
    group=find_tiles(q,key,limit)
    return group if group else competition.supported(q,key,limit)
def nominate(q,out,vision,journal,subset):
    if not subset or not isinstance(subset[0][2],dict):
        return base.nominate(q,out,vision,journal,subset)
    rows=[];items=[];meta=[]
    for score,r,plan in subset:
        row,ratio=overview_row(q,r,plan)
        meta.append(dict(id=r['id'],coverage=plan['summary'],model=[v['name']for v in plan['primary']],feedback=[v['name']for v in plan['review']],overview=ratio))
        if ratio<.6:continue
        rows.append(row);items.append((score,r,plan))
    save(out/'tile-choices.json',meta)
    if rows:writepic(out/'sections.jpg',np.vstack(rows))
    for i in range(min(3,len(rows))):
        names=['row_'+str(i+1)for i in range(len(rows))]
        ids={k:v[1]['id']for k,v in zip(names,items)}
        guide=('Each row shows one large building section. Left is an overhead projection from many calibrated photographs. Blank grey is unknown. Middle and right are closer survey photographs showing parts of that section. Choose ONE row with clearly measurable roof geometry (sloping folds, ridges or repeating roof structures), identifiable perimeter and the best evidence for recovering shape. Rows start at row_1 from the top. Do not choose the ground or a collection of machines. Choose abstain if no roof is clear.')
        call=vision.ask('choose_subject',[np.vstack(rows)],guide,names+['abstain'])
        if call['tool']=='abstain':
            journal.note('select','abstain',ids=ids,vision=call)
            save(out/'result.json',dict(status='abstain',reason='no confident roof in multi-view montage',vision=call))
            return
        j=names.index(call['tool']);score,r,plan=items.pop(j);rows.pop(j)
        try:
            ev=TileEvidence(q,r,plan)
            metrics=ev.compare(ev.initial)
            require(metrics['views']>=2 and metrics['pixels']>=90,'incomplete multi-view verification')
        except ValueError as e:
            journal.note('select','rollback',ids=ids,id=r['id'],reason=str(e),decision=call);continue
        journal.note('select','keep',ids=ids,id=r['id'],score=score,decision=call,multi=True)
        save(out/'views.json',dict(subject=r,primary=ev.model,review=ev.review,projection='local ENU; +0.5 pixel centres',union=plan['summary']))
        return ev
    base.no_target(q,out,vision,journal,'insufficient repeat depth observations')
def inspect_outline(body,old,others,water,locked):
    """New protrusions must neither swallow water nor enter a neighboring building."""
    new=sh.from_geojson(body.details['ring'])
    require(new.is_valid and new.geom_type=='Polygon' and new.area>0,'footprint is invalid')
    checked=body.checks()
    new_area=new.difference(old).area
    intrusion=max([new.intersection(b).difference(old).area for b in others if new.intersects(b)]+[0.])
    wet=int((cells(new,water.shape)&~cells(old,water.shape)&water).sum())
    err=new.symmetric_difference(old).area
    outside=int((~sh.covers(new.buffer(1.e-4),sh.points(body.vertices[:,:2]))).sum())
    ok=not wet and intrusion<=1.e-5 and not outside and (not locked or err<=1.e-5)
    return dict(passed=bool(ok),locked=locked,area=new.area,new_area=new_area,changed_area=err,water_added=wet,neighbour_intrusion=intrusion,outside=outside,mesh=checked)
def boundary(ev,body):
    old=ev.poly
    others=[sh.from_geojson(r['polygon']) for r in load(ev.q.root/'assembly/inventory.json') if r['cls']=='building' and r['status']!='candidate' and r['id']!=ev.rec['id']]
    with np.load(ev.q.root/'assembly/land.npz') as a:water=(a['w']>0)|a['ambig']
    return inspect_outline(body,old,others,water,bool(ev.rec.get('support_group')))
def screen(ev):
    fit=clone(evidence_tools,toolset=adaptive.tools).analyze if isinstance(ev,TileEvidence) else evidence_tools.analyze
    scores,models=fit(ev)
    for k,item in scores['options'].items():
        body=models[k]
        report=boundary(ev,body)
        item['boundary']=report
        if not report['passed']:item['valid']=False
    return scores,models
def roof(ev,vision,journal,out):
    check=clone(competition,analyze=screen)
    return check.shape_review(ev,RetryTool(ev,vision,journal,out),journal,out)
def edge(ev,vision,journal,out,body):
    edited=competition.cornice(ev,vision,journal,out,body)
    if edited is body:return body
    details=boundary(ev,edited)
    save(out/'setback-guard.json',details)
    if details['passed']:return edited
    journal.note('cornice','revert',reason='setback guard',safety_gate=False)
    return body
def texture_pool(ev,max_count=26):
    if isinstance(ev,TileEvidence):
        return [t for t in atlas.texture_cameras(ev,2*max_count)if not split_role(t['name'])][:max_count]
    return atlas.texture_cameras(ev,max_count)
def release(q,ev,out,final,actions,texture=None):
    test=boundary(ev,final)
    save(out/'boundary.json',test)
    require(test['passed'],'illegal building expansion')
    if isinstance(ev,TileEvidence):
        views=[r['name']for r in texture['views']] if texture else []
        tags=[n for p in final.details.get('panels',[])for n in p['views']]
        require(not any(split_role(n) for n in views+tags),'feedback photo re-used for appearance')
    base.deliver(q,ev,out,final,actions,texture)
def run_tiles(root,subject=None):
    package=clone(base,edit_roof=roof,edit_cornice=edge,nominate=nominate,candidates=options,Session=ReviewSession,
             bake=clone(atlas,texture_cameras=texture_pool).bake,search=clone(panels,texture_cameras=texture_pool).search,deliver=release)
    return package.session(root,subject)
def stamp_files():
    files = {n:sha(X/n) for n in ['tiled.py','adaptive.py','tile_views.py','TILED.md','competition.py','agent_loop.py','RETRY.md','architect.py','bake.py','panels.py','roof_tools.py','evidence_tools.py','wall_tools.py','spans.py','plateaus.py','structure_pass.py']}
    files.update(package_hashes(X, sha))
    return files
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('site')
    ap.add_argument('batch')
    ap.add_argument('subject',nargs='?')
    ap.add_argument('--parent')
    a=ap.parse_args()
    path=path_for(a.site,a.batch)
    with exclusive(path,'agent'):
        mutable(path)
        if a.parent:fork(path_for(a.site,a.parent),path)
        signature=stamp_files()
        if (path/'tile-revision.json').exists():require(load(path/'tile-revision.json')==signature,'changed roof controller')
        else:save(path/'tile-revision.json',signature)
        run_tiles(path,a.subject)
