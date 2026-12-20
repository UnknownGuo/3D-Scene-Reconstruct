"""Complete the 'retry' tool using NEW observations. Never reinterpret a model's hard veto."""
from competition import *
import competition
from fork_review import fork
def overlays(body,probe,size=290):
    """An observed image with the visible eave outline and sharp interior fold lines of the proposed mesh."""
    cam=probe['cam'];D=probe['D'];pic=probe['pic'].copy()
    im,z,idx=paint(body.tri,cam)
    roof=(idx>=0)&(normals(body.tri)[idx,2]>.13)
    band=roof&~cv2.erode(roof.astype('u1'),np.ones((3,3),'u1')).astype(bool)
    band&=(D<=0)|(D>z-.75)
    sz=max(1,int(round(max(D.shape)/size)))
    if sz>1:band=cv2.dilate(band.astype('u1'),np.ones((sz,sz),'u1')).astype(bool)
    pic[band]=[242,178,41]
    # Reuse the crease visibility test at native crop resolution.
    middle=sketch(body,dict(probe,pic=pic),size)
    return middle[:,size:2*size]
def diagnostic(ev,candidate):
    angles=[];probes=[]
    for group,cap in [('review',1),('model',2)]:
        subset=[t for t in getattr(ev,group) if ev.pool[t['name']]['target'].sum()>=45]
        for _ in range(min(cap,len(subset))):
            def merit(t):
                rank=min((np.linalg.norm(np.asarray(t['orientation'])-a) for a in angles),default=.5)
                return np.sqrt(ev.pool[t['name']]['target'].sum())*(.32+min(1.,rank))
            row=max(subset,key=merit)
            subset.remove(row)
            probes.append(row['name']);angles.append(np.asarray(row['orientation']))
    require(len(set(probes))==len(probes)>=2,'at least two camera viewpoints needed')
    images=[]
    for n in probes:
        view=ev.pool[n]
        images.append(np.hstack([clip_image(view['pic'],290),overlays(ev.initial,view),overlays(candidate,view)]))
    return np.vstack(images),probes
def expansion(ev,candidate):
    a=ev.compare(ev.initial,'model');b=ev.compare(candidate,'model')
    require(a['views']==b['views'] and a['pixels']==b['pixels'],'unequal validation pixels')
    penalty=.032 if candidate.name=='facets' else 0.
    return dict(before=a,after=b,passed=bool(b['views']>=2 and approved_score(a,b,penalty)))
class RetryTool:
    """Delegate every normal call to the existing model. One explicit tool transition for an ambiguous verdict."""
    def __init__(self,ev,vlm,journal,out):
        self.ev=ev;self.vlm=vlm;self.log=journal;self.out=out;self.proposal=None;self.checked=set()
    def ask(self,stage,images,instruction,allowed):
        verdict=self.vlm.ask(stage,images,instruction,allowed)
        if stage=='compare_roofs':self.proposal=verdict['tool']
        if stage!='review_roof' or verdict['tool']!='retry':return verdict
        key=self.proposal
        if key not in ('plane','hip','gable','facets') or key in self.checked:return verdict
        self.checked.add(key)
        ranking=load(self.out/'ranking.json')
        if key not in ranking['survived']:return verdict
        body=Body.read(self.out/'options'/key)
        require(body.name==key,'wrong proposal under review')
        record=expansion(self.ev,body)
        if not record['passed']:
            save(self.out/('retry-'+key+'.json'),record)
            self.log.note('recheck','skip',candidate=key,review=verdict,reason='not supported in two additional model views')
            return verdict
        sheet,observations=diagnostic(self.ev,body)
        writepic(self.out/('retry-'+key+'.png'),sheet)
        more=self.vlm.ask('inspect_projected_creases',[sheet],
            'New observations for the requested recheck. Each row is a different camera. LEFT: photograph. CENTRE: original eaves and roof edges on the photo. RIGHT: proposed eaves and folds on the same photo. Gold outlines the projected eaves, cyan marks internal roof creases. Compare to the true outer edges and ridges in the photographs, allowing for occlusion. Choose keep only if the right projection explains the observed roof better in multiple views. Choose retry if alignment is uncertain or a worse fit. Choose revert for a wrong object or broken model.',['keep','retry','revert'])
        record.update(views=observations,first=verdict,second=more)
        save(self.out/('retry-'+key+'.json'),record)
        self.log.note('recheck','keep' if more['tool']=='keep' else 'rollback',candidate=key,review=verdict,recheck=more,before=record['before']['loss'],after=record['after']['loss'],safety_gate=True,observations=observations)
        return more
def reviewed_shape(ev,vision,journal,out):
    return competition.shape_review(ev,RetryTool(ev,vision,journal,out),journal,out)
def run(root,key=None):
    helper=clone(base,edit_roof=reviewed_shape,edit_cornice=cornice,candidates=supported,Session=ReviewSession)
    return helper.session(root,key)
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
        report=dict(controller=sha(__file__),judge=sha(X/'competition.py'),protocol=sha(X/'RETRY.md'))
        if (path/'review.json').exists():require(load(path/'review.json')==report,'controller changed')
        else:save(path/'review.json',report)
        run(path,a.subject)
