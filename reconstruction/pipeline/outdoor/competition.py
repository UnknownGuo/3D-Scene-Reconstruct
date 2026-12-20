"""Second pass: match the roof topology across admissible choices. Reuse the original agent and guards."""
import architect as base
from architect import *
from builders import clone
from vision_session import Session
import select
class ReviewSession(Session):
    # A 9 GB offline checkpoint competes for the same spindle as stereo fusion.
    # Maintain the request deadline, only allow extra time for file verification and initial GPU upload.
    def receive(self,kind):
        if kind=='ready':
            require(select.select([self.worker.stdout],[],[],900)[0],'checkpoint did not load')
        return super().receive(kind)
def shortlist(rows):
    reasons={k:'geometric guard' for k,r in rows.items() if not r['valid']}
    valid=[k for k in rows if k not in reasons]
    simple=[k for k in valid if k!='facets']
    if simple and 'facets' in valid:
        k=min(simple,key=lambda t:rows[t]['score'])
        item=rows[k];fit=item['fit'];sc=item['metrics']
        if (fit['p50']<=.15 and fit['p90']<=.45 and sc['hit']>=.90 and item['score']<=rows['facets']['score']+.10):
            reasons['facets']='regular roof fits within tolerance'
            valid.remove('facets')
    valid.sort(key=lambda t:rows[t]['score'])
    kept=[]
    for k in valid:
        r=rows[k];v=r['metrics'];ties=[]
        for q in kept:
            item=rows[q];u=item['metrics']
            lower=item['score']<=r['score']-max(.025,.075*r['score'])
            safer=u['mean_depth']<=v['mean_depth']-.020 and u['hit']>=v['hit']-.010 and u['overlap']>=v['overlap']-.010
            if lower and safer:ties.append(q)
        if ties:reasons[k]='dominated by '+ties[0]
        else:kept.append(k)
    return kept,reasons
def approved_score(original,trial,penalty):
    return bool(trial['loss']+penalty<=original['loss']-max(.012,.035*original['loss']) and trial['hit']>=original['hit']-.04 and trial['overlap']>=original['overlap']-.06)
def seams(body):
    """Only physical interior roof creases, not coplanar triangulation edges."""
    mesh=body.mesh();pair=mesh.face_adjacency
    n=normals(body.tri)[pair];ang=(n[:,0]*n[:,1]).sum(1)
    e=mesh.face_adjacency_edges[(n[:,:,2]>.13).all(1)&(ang<np.cos(np.radians(8)))]
    lines=body.vertices[e]
    return lines[np.linalg.norm(lines[:,0]-lines[:,1],axis=-1)>.14]
def sketch(body,view,size):
    f=view['cam'];w,h=f[-2:]
    face=normals(body.tri)
    roof=face[:,2]>.13
    color=flat(body.tri)
    # Different roof normals receive different colors even when the lighting would be symmetric.
    color[roof]=np.clip(np.c_[157+101*face[roof,0],165+96*face[roof,1],90+94*face[roof,2]],48,248).astype('u1')
    solid,dep,idx=paint(body.tri,f,color)
    ink=view['pic'].copy();edges=seams(body)
    ratio=max(w,h)/max(size,1)
    for a,b in edges:
        # Draw short visible line segments only.
        m=min(512,max(6,int(np.linalg.norm(a-b)/.07)))
        points=np.linspace(a,b,m+1)
        uvz=camera_xyz(points,f);x,y=np.floor(uvz[:,:2]).astype(int).T
        inside=(x>=0)&(x<w)&(y>=0)&(y<h)&(uvz[:,2]>0)
        ids=np.flatnonzero(inside)
        valid=inside.copy()
        z=uvz[ids,2];D=view['D'][y[ids],x[ids]]
        valid[ids]=(abs(dep[y[ids],x[ids]]-z)<.35)&((D<=0)|(D>z-.75))
        for j in np.flatnonzero(valid[:-1]&valid[1:]):
            cv2.line(ink,(x[j],y[j]),(x[j+1],y[j+1]),(0,242,213),max(1,int(round(1.65*ratio))),cv2.LINE_AA)
    return np.hstack([clip_image(view['pic'],size),clip_image(ink,size),clip_image(solid,size)])
def compare_sheet(ev,models,names):
    size=288 if len(names)<4 else 227
    views=sorted((ev.pool[t['name']] for t in ev.model),key=lambda t:-t['target'].sum())
    ref=views[0];return np.vstack([sketch(models[n],ref,size) for n in names])
def shape_review(ev,vision,journal,out):
    try:scores,models=analyze(ev)
    except (ValueError,RuntimeError,sh.errors.GEOSException,np.linalg.LinAlgError) as e:
        journal.note('fit_roof','rollback',reason=str(e));return ev.initial
    save(out/'alternatives.json',scores)
    rows=scores['options'];allnames=sorted(rows,key=lambda key:rows[key]['score'])
    if not allnames:
        journal.note('fit_roof','rollback',reason='no valid proposal');return ev.initial
    permitted,excluded=shortlist(rows)
    instructions=('Inspect the centre building roof from multiple survey views. Choose the roof editing tool that matches the observed ridge lines. plane = flat or mono-pitch. gable = two roof planes meeting in one ridge. hip = four pitches meeting at a point or short ridge. facets = irregular, multi-pitch or complex compound roof. retain = reject edits if the roof is unclear. Fit errors (smaller is better) '+json.dumps({k:round(rows[k]['score'],3) for k in allnames})+'. Prefer simple geometry for clear straight ridges.')
    proposal=vision.ask('select_roof',[ev.inputs(3,310)],instructions,allnames+['retain'])
    first=proposal['tool']
    sheet=compare_sheet(ev,models,allnames)
    writepic(out/'roof-choices.png',sheet)
    save(out/'ranking.json',dict(rows=allnames,survived=permitted,excluded=excluded,first=proposal,source=sha(__file__)))
    if first in excluded:
        journal.note(first,'rollback',reason=excluded[first],selection=proposal,safety_gate=False,before=scores['original']['loss'],after=rows[first]['metrics']['loss'])
    if first=='retain' or not permitted:
        journal.note('roof','retain',reason='no clear admissible roof' if not permitted else 'visual abstention',decision=proposal)
        return ev.initial
    picks=permitted.copy()
    for _ in range(min(3,len(picks))):
        if not picks:break
        current=compare_sheet(ev,models,picks)
        guide=('One candidate per row, top to bottom '+json.dumps(picks)+'. Left: untouched photo. Centre: same photo with projected cyan creases. Right: untextured roof planes coded by slope. Compare the actual ridges, eaves, and shape, ignoring tile texture. Do not count shadows as creases. Flat surfaces need no ridges, one long line suggests a gable, diagonal ridges converging to a point or short ridge suggest a hip. Select the best visually supported geometry from these depth-tested choices. Reject them all with retain for a wrong building, broken topology or an unclear footprint.')
        choice=vision.ask('compare_roofs',[current],guide,picks+['retain'])
        if choice['tool']=='retain':
            journal.note('roof','retain',decision=choice);return ev.initial
        k=choice['tool'];picks.remove(k)
        item=rows[k];body=models[k]
        body.export(out/'options'/k)
        proof=ev.pair(ev.initial,body,2,300)
        verdict=vision.ask('review_roof',[proof],'Survey verification in a different view. Left is the original photo, centre the current geometry, right the proposed roof. Ignore colour. Keep if the shape and extent are at least as good as the initial solid. Retry for a wrong outline. Revert for a different building.',['keep','retry','revert'])
        guard=item['valid'] and approved_score(scores['original'],item['metrics'],.032 if k=='facets' else 0.)
        ok=verdict['tool']=='keep' and guard
        journal.note(k,'commit' if ok else 'rollback',selection=choice,initial=proposal,review=verdict,safety_gate=bool(guard),before=scores['original']['loss'],after=item['metrics']['loss'])
        if ok:return body
        if verdict['tool']=='revert':break
    return ev.initial
def cornice(ev,vision,journal,out,body):
    result=base.edit_cornice(ev,vision,journal,out,body)
    if result is body:return result
    s=ev.compare(ev.initial);m=ev.compare(result)
    if approved_score(s,m,.032 if body.name=='facets' else 0.):return result
    journal.note('cornice','revert',reason='post-edit guard',before=s['loss'],after=m['loss'],safety_gate=False)
    return body
def supported(q,key,limit):
    group=base.candidates(q,key,limit=max(limit*4,16))
    return [item for item in group if item[1]['status']!='candidate'][:limit]
def run(root,subject=None):
    helper=clone(base,edit_roof=shape_review,edit_cornice=cornice,candidates=supported,Session=ReviewSession)
    return helper.session(root,subject)
if __name__=='__main__':
    p=path_for(*sys.argv[1:3])
    with exclusive(p,'agent'):run(p,sys.argv[3] if len(sys.argv)>3 else None)
