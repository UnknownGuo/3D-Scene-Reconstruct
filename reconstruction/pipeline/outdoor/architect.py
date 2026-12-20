"""A local, bounded 3D edit agent. Geometry is owned by tools, never arbitrary generated code."""
from bake import *
from wall_tools import propose_wall
from panels import search,subdivide
from vision_session import Session
from lock_scene import mutable
import shutil

class Journal:
    def __init__(self,path):
        self.path=path
        self.events=[]
    def note(self,tool,action,**info):
        item=dict(time=stamp(),tool=tool,action=action,**info)
        self.events.append(item)
        save(self.path/'trace.json',self.events)
        log(tool,action)
def approved(b,group):
    """No review picture may be sampled by texture or facade-contrast tools."""
    return {q['name'] for q in getattr(b,group)}
def choose_angle(body,mask=None):
    # Maximise the projected area of directly visible walls, with an approximately isometric default.
    n=normals(body.tri);A=body.mesh().area_faces
    visibility=np.ones(len(A))
    if body.color_uv is not None and mask is not None:
        centres=body.color_uv.mean(1)
        valid=np.isfinite(centres).all(1)
        ix,iy=np.floor(centres[valid]).astype(int).T
        visibility[:]=0;visibility[valid]=np.where(mask[iy,ix]==1,1.,.12)
    candidates=[]
    for az in np.arange(-180,180,5):
        a=np.radians(float(az));direction=np.array([np.sin(a),-np.cos(a),0.])
        cos=n@direction
        wall=(abs(n[:,2])<.15)&(cos>0)
        all_area=(A[wall]*cos[wall]).sum()
        real_area=(A[wall]*cos[wall]*visibility[wall]).sum()
        balance=np.sqrt((A[wall]*np.maximum(0.,cos[wall]-.17)**.45).sum()/max(all_area,.01))
        score=(real_area+.18*all_area)*balance
        candidates.append((score,az))
    k=max(candidates,key=lambda t:t[0])[1]
    return [int(k),38 if np.ptp(body.vertices,0)[2]>.68*np.ptp(body.vertices,0)[:2].max() else 43]
def detail_image(body,angle,w=960,h=750,view=None,marked=False):
    if view is None:view=look(body.tri,*angle,w,h,.08)
    pic,z,idx=paint(body.tri,view,uv=body.color_uv,atlas=body.atlas,ortho=True)
    if marked:
        for pts in body.details.get('panel_xyz',[]):
            projected=iso(np.array(pts),view);xx,yy=np.rint(projected[:,:2]-.5).astype(int).T
            x,y=np.rint(projected.mean(0)[:2]-.5).astype(int)
            if 0<=x<w and 0<=y<h and abs(z[y,x]-projected[:,2].mean())<.32:
                cv2.polylines(pic,[np.c_[xx,yy].astype('i')],True,(0,181,188),3,cv2.LINE_AA)
    return pic
def deliver(q,ev,out,final,actions,texture=None):
    ini=ev.initial
    ini.export(out/'initial');final.export(out/'final')
    src='baking'
    mask=np.load(out/src/'atlas_source.npz')['method'] if texture is not None else None
    angle=choose_angle(final,mask)
    view=look(np.concatenate([ini.tri,final.tri]),*angle,1152,880,.065)
    writepic(out/'before.png',detail_image(ini,angle,1152,880,view))
    writepic(out/'after.png',detail_image(final,angle,1152,880,view))
    writepic(out/'features.png',detail_image(final,angle,1152,880,view,True))
    writepic(out/'evidence.png',ev.pair(ini,final,3,416))
    writepic(out/'references.jpg',ev.inputs(3,396))
    before=ev.compare(ini);after=ev.compare(final)
    frames=[i['name'] for i in texture['views'] if i['chosen']] if texture else []
    require(set(frames)<=set(q.names) and not set(frames)&approved(ev,'review'),'source leakage')
    require(all(set(t['views'])<=set(q.names)-approved(ev,'review') for t in final.details.get('panels',[])),'panel leakage')
    plan=dict(id=ev.rec['id'],angle=angle,model=final.name,before=before,after=after,atlas_views=frames,model_crops=sorted(approved(ev,'model')),internal_review=sorted(approved(ev,'review')),panels=len(final.details.get('panels',[])),trace_sha=sha(out/'trace.json'),input_sha=q.source['digest'],coarse_sha=sha(q.root/'assembly/Scene.blend'),surface=texture and dict(roof=texture['roof'],walls=texture['walls']))
    save(out/'decision.json',plan)
def package(root,out):
    record=load(out/'decision.json')
    require(record['coarse_sha']==sha(root/'assembly/Scene.blend') and record['trace_sha']==sha(out/'trace.json'),'decision changed')
    if not (out/'Building.ui.json').exists():
        safe_run(['bash',X/'detail.sh',root,out],out/'blender.log',env(),cwd=X)
    check=load(out/'asset-check.json')
    require(check['sha256']==sha(out/'Building.blend') and check['edit_reopen'] and check['original_preserved'],'invalid detail')
    info=dict(status='accepted' if record['model']!='initial' or record['atlas_views'] else 'unchanged',id=record['id'],model=record['model'],file='Building.blend',asset=check,decision_sha=sha(out/'decision.json'),review_engine=load(out/'engine.json')['model'])
    save(out/'result.json',info)
    log('detailed asset',record['id'],record['model'],info['status'])
def no_target(q,out,vision,journal,reason):
    im=np.asarray(Image.open(q.work/'orthophoto.png').convert('RGB'))
    judgement=vision.ask('survey',[im],'There is no building with four usable registered views. Inspect this training mosaic. Choose request_coverage if a probable roof is visible or abstain if not. Do not invent geometry.',['request_coverage','abstain'])
    journal.note('survey','abstain',decision=judgement,reason=reason)
    save(out/'result.json',dict(status='abstain',reason=reason,vision=judgement))
def nominate(q,out,vision,journal,subset):
    if not subset:
        no_target(q,out,vision,journal,'no supported building');return
    # Two best different views for each independent candidate.
    candidates0=[];rows=[]
    for score,r,cams in subset:
        model,_=select_views(cams);tiles=[]
        for row in model[:2]:
            x,y,X1,Y=row['crop'];tiles.append(clip_image(read_input(q,row['name'])[y:Y,x:X1],236))
        if len(tiles)<2:continue
        candidates0.append((score,r,cams))
        rows.append(np.hstack(tiles))
    if not rows:
        no_target(q,out,vision,journal,'no supporting crops');return
    kept=0
    while rows and kept<3:
        kept+=1;names=['row_'+str(i+1) for i in range(len(rows))]
        ids={name:x[1]['id'] for name,x in zip(names,candidates0)}
        call=vision.ask('choose_subject',[np.vstack(rows)],'Each row shows two views of ONE possible building. Select a row with a clearly visible complete building roof, walls and roof shape detail where possible. Rows run top to bottom starting at row_1. Exclude vegetation, machinery and ground. Use abstain only if no actual building is identifiable.',names+['abstain'])
        if call['tool']=='abstain':
            journal.note('select','abstain',ids=ids,vision=call)
            save(out/'result.json',dict(status='abstain',reason='no confident visual identification',vision=call))
            return
        j=names.index(call['tool']);score,r,cams=candidates0.pop(j);rows.pop(j)
        try:
            ev=Evidence(q,r,cams)
            m=ev.compare(ev.initial)
            if m['pixels']<90:raise ValueError('too little independent roof support')
        except ValueError as e:
            journal.note('select','rollback',ids=ids,reason=str(e),decision=call);continue
        journal.note('select','keep',ids=ids,id=r['id'],decision=call,score=score)
        save(out/'views.json',dict(subject=r,primary=ev.model,review=ev.review,projection='local ENU; +0.5 pixel centres'))
        return ev
    no_target(q,out,vision,journal,'insufficient verified roof coverage')
def edit_roof(ev,vision,journal,out):
    initial=ev.initial
    try:
        scores,options=analyze(ev)
    except (ValueError,RuntimeError,sh.errors.GEOSException,np.linalg.LinAlgError) as e:
        journal.note('fit_roof','rollback',reason=str(e));return initial
    save(out/'alternatives.json',scores)
    picks=sorted(scores['options'],key=lambda t:scores['options'][t]['score'])
    if not picks:
        journal.note('fit_roof','rollback',reason='no valid proposal');return initial
    context=ev.inputs(3,310)
    # Model selects the representation from images. Metrics can veto a plausible-looking edit.
    for trial in range(min(3,len(picks))):
        if not picks:break
        descriptors={k:round(scores['options'][k]['score'],3) for k in picks}
        note=('Inspect the centre building roof from multiple survey views. Choose the roof editing tool that matches the observed ridge lines. plane = flat or mono-pitch. gable = two roof planes meeting in one ridge. hip = four pitches meeting at a point or short ridge. facets = irregular, multi-pitch or complex compound roof. retain = reject edits if the roof is unclear. Fit errors (smaller is better) '+json.dumps(descriptors)+'. Prefer simple geometry for clear straight ridges.')
        if trial:note+=' A previous proposal was rejected. Select an alternative or retain the original.'
        c=vision.ask('select_roof',[context],note,picks+['retain'])
        name=c['tool']
        if name=='retain':
            journal.note('roof','retain',decision=c);break
        candidate=options[name];val=scores['options'][name];picks.remove(name)
        candidate.export(out/'options'/name)
        row=ev.pair(initial,candidate,2,292)
        review=vision.ask('review_roof',[row],'Each row: target photo on LEFT, original solid at centre, proposed geometry on RIGHT, identical camera. Ignore colours and lighting. Keep if the right roof shape, peak and footprint match the photo at least as well. Retry for a wrong outline. Revert if the target is not a building.',['keep','retry','revert'])
        committed=val['valid'] and review['tool']=='keep'
        journal.note(name,'commit' if committed else 'rollback',selection=c,review=review,safety_gate=val['valid'],before=scores['original']['loss'],after=val['metrics']['loss'])
        if committed:return candidate
        if review['tool']=='revert':break
        picks=[p for p in picks if scores['options'][p]['valid']]
    return initial
def edit_cornice(ev,vision,journal,out,body):
    try:result,report=propose_wall(ev,body)
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        journal.note('cornice','rollback',reason=str(e));return body
    save(out/'wall.json',report)
    if result is None:
        journal.note('cornice','skip',reason=report['reason']);return body
    pair=ev.pair(body,result,2,320)
    statement='Left photo, centre current shell, right new roof overhang and facade plane fitted from vertical points. Choose add_eaves if this preserves the structure and is consistent with the building. Keep existing for broken walls or displaced roof. The proposed tool does not add extra storeys.'
    v=vision.ask('cornice',[pair],statement,['add_eaves','keep_existing'])
    if v['tool']=='add_eaves' and report['valid']:
        journal.note('cornice','commit',review=v,safety_gate=True)
        result.export(out/'options'/'cornice');return result
    journal.note('cornice','rollback',review=v,safety_gate=report['valid']);return body
def edit_surface(ev,vision,journal,out,body):
    c=vision.ask('select_surface',[ev.inputs(3,304)],'Select project_rgb to transfer the visible roof and wall colours from the calibrated photographs if the building is visible. Select neutral only for severe obstruction. Missing areas remain neutral; no invented decoration.',['project_rgb','neutral'])
    if c['tool']!='project_rgb':
        journal.note('appearance','retain',decision=c);return body,None
    textured,meta=bake(ev,body,out/'baking')
    old=ev.compare(body);new=ev.compare(textured)
    guard=(meta['roof'] is not None and meta['roof']['direct']>.38 and new['mae']<old['mae']*.954)
    before=ev.pair(body,textured,2,308)
    resp=vision.ask('review_surface',[before],'Each row shows reference, current geometry, proposed photo projection. Consider the centre roof and directly visible wall, ignoring the background. Unobserved surfaces stay neutral. Keep if the right building matches the photograph better. Roll back if colours or location clearly belong to another object.',['keep','rollback'])
    ok=resp['tool']=='keep' and guard
    journal.note('appearance','commit' if ok else 'rollback',decision=c,review=resp,safety_gate=bool(guard),before=old['mae'],after=new['mae'],coverage=meta['direct'])
    return (textured,meta) if ok else (body,None)
def edit_panels(ev,vision,journal,out,body,meta):
    if meta is None:return body
    mask=np.load(out/'baking/atlas_source.npz')['method']
    entries,pics=search(ev,body,meta,mask)
    save(out/'openings.json',entries)
    if not entries:
        journal.note('panel','skip',reason='no facade rectangle seen with strong contrast on two source views');return body
    sheet=np.vstack(pics)
    writepic(out/'panel-crops.png',sheet)
    v=vision.ask('panel_regions',[sheet],'Each row shows the same wall rectangle observed in two camera views. Mark all if they all look like real windows or shutters, mark the first only if only that one is clear. Skip for shadows, clutter, vegetation or uncertain content. This subdivides flat faces, without inventing depth.',['mark_all','first_only','skip'])
    if v['tool']=='skip':
        journal.note('panel','skip',review=v);return body
    sel=entries if v['tool']=='mark_all' else entries[:1]
    try:
        result=subdivide(body,meta,sel)
        a,b=ev.compare(body),ev.compare(result)
        require(abs(b['mean_depth']-a['mean_depth'])<.002 and abs(b['mae']-a['mae'])<.8,'reprojection changed after planar subdivision')
    except (ValueError,RuntimeError,sh.errors.GEOSException,np.linalg.LinAlgError) as e:
        journal.note('panel','rollback',reason=str(e),review=v);return body
    journal.note('panel','commit',count=len(sel),review=v);return result
def session(root,key=None):
    mutable(root)
    out=root/'agent';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():
        result=load(out/'result.json')
        require(not key or key==result.get('id'),'change subject in a fresh run')
        if result['status']!='abstain':package(root,out)
        log('already reviewed',result.get('id'));return
    if (out/'decision.json').exists():package(root,out);return
    if (out/'trace.json').exists() or (out/'steps').exists():
        alt=root/('agent-failed-'+str(int(time.time())));require(not alt.exists(),'conflicting trace directory')
        out.rename(alt);out.mkdir()
    j=Journal(out);q=Scene(root,check=False);coarse=q.root/'assembly'
    require(sha(coarse/'Scene.blend')==load(coarse/'qa.json')['sha'] and not load(coarse/'qa.json')['errors'],'unverified coarse scene')
    require(sha(coarse/'inventory.json')==load(coarse/'coarse.json')['inventory'] and sha(coarse/'solids.npz')==load(coarse/'coarse.json')['mesh_sha'],'object input drift')
    opts=candidates(q,key,limit=4)
    save(out/'input.json',dict(source=q.source['digest'],registered=len(q.names),candidate_ids=[x[1]['id'] for x in opts],requested_id=key,coarse=sha(coarse/'Scene.blend'),code={p.name:sha(p) for p in X.glob('*.py')}))
    with Session(out) as v:
        ev=nominate(q,out,v,j,opts)
        if ev is None:return
        roof=edit_roof(ev,v,j,out)
        fitted=edit_cornice(ev,v,j,out,roof)
        texture,meta=edit_surface(ev,v,j,out,fitted)
        final=edit_panels(ev,v,j,out,texture,meta)
        review=v.ask('final_review',[ev.pair(ev.initial,final,2,330)],'Final same-camera survey check. Left target, middle original, right edited building. Commit when the edited building matches the observed roof and location without obvious corruption. Revert for a different building or major geometry failure. Unobserved gray faces are intentional.',['commit','revert'])
        if review['tool']=='revert':final=ev.initial;meta=None
        j.note('final',review['tool'],decision=review)
        deliver(q,ev,out,final,j,meta)
    package(root,out)
if __name__=='__main__':
    root=path_for(*sys.argv[1:3])
    with exclusive(root,'agent'):session(root,sys.argv[3] if len(sys.argv)>3 else None)
