"""Audit an optional mixed display. Keep all original decisions, scores, models and RT input unchanged."""
from foundation import *
from audit import bundles,tris,clip_pairs,part
from join_policy import Scene,self_count
from meshcraft import solid
from thresholds import MODES,HEIGHTS,violations
import subprocess,tempfile
from collections import Counter
from pathlib import Path
BASE=Path(__file__).resolve().parent
def mix(db,use):
    meta,arr,layers=db
    def ids(keys,included):
        return [u for u in keys if ((meta[u]['cls']=='building'and meta[u]['parent_id']in use)==included)]
    return sorted(ids(layers[0],False)+(ids(layers[7],True)if use else []))
def audit(db,view,use,types,final=False):
    m,a,l=db
    q=Scene(db,view)
    bad={};done={}
    for k in sorted(use):
        t=q.bodies[k]
        if types[k]=='modules':
            extra=np.vstack([tris(db,u)for u in l[8] if m[u]['parent_id']==k])
            base=np.vstack([tris(db,k+'.'+s)for s in ['wall','roof']])
            own=self_count(extra)+clip_pairs(extra,base)
            hit=q.contacts(k,extra)
        else:
            own=self_count(t)if final else 0
            hit=q.contacts(k,t)
            if final:solid(part(db,k+'.outline.wall'),part(db,k+'.outline.roof'))
        if hit or own:bad[k]=dict(scene=hit,internal=own)
        done[k]=dict(intersections=hit,internal=own)
    return bad,done
def prepare(site):
    db=bundles('.');m,a,l=db
    gate=load('join.json')
    typ={k:z['alt']for k,z in gate.items() if z['alt']}
    g=load(ROOT/'checks/thresholds'/(site+'.json'))
    need(g['name']==site and digest('model.blend')==g['binding'],'threshold scope')
    scores=load('display_book.json')['entries']
    need(set(typ)==set(g['pairs']),'mismatched alternates')
    for k in typ:
        real=violations(scores[k]['summary']);v=g['pairs'][k]
        need(clean(real)==v['failed'] and typ[k]==v['typ'],'stale threshold test')
    use={k for k,v in g['pairs'].items() if not v['failed']}
    initial=sorted(use)
    steps=[]
    while use:
        # A deselected neighbour can expose its original larger shell. Resolve
        # new contacts until the selected set and its surroundings agree.
        lay=mix(db,use)
        bad,_=audit((m,a,l+[lay]),len(l),use,typ)
        if not bad:break
        steps.append(bad);use-=set(bad)
    lay=mix(db,use)
    if typ:need(len(l)==9 and set(l[8])==set(load('plan.json')['refinement']['added']),'invalid candidate masks')
    need(len(lay)==len(set(lay)) and (not typ or all((u in lay)==(m[u]['parent_id'] in use)for u in l[8])),'wrong mixture')
    need(not any(m[u]['source']!='inferred' or u in l[1]for u in set(lay)-set(l[0])),'unregistered view source')
    rec=dict(site=site,source_sha256=g['binding'],selected=sorted(use),withheld=sorted(set(typ)-use),qualified=initial,
             filtered_contacts=steps,criteria=list(HEIGHTS),roles=list(MODES),thresholds=g['pairs'],
             scope='Optional view selected with both development groups. Thresholds apply per building per group, not per frame. Never used for acceptance or EM.',
             candidate_file=None,independent_acceptance=False,original_layers=len(l),added_layers=0)
    return rec,lay,typ
def build(site,rec,lay,typ):
    srcdir=Path.cwd();base=ROOT/'checks'/'review'
    base.mkdir(exist_ok=True,parents=True)
    dest=base/site
    if not typ:return rec
    p=load('plan.json');need(len(p['layers'])==9,'expected 01–09')
    p['layers'].append('10 三档复核 · 部分候选')
    p['numbers']['levels']['10']=len(lay)
    for name in lay:p['objects'][name]['layers'].append(10)
    # Generate and check the copy away from the original exports.
    stage=Path(tempfile.mkdtemp(prefix=site+'-',dir=base))
    save(stage/'plan.json',p);save(stage/'switch.json',rec)
    (stage/'plan.npz').symlink_to(srcdir/'plan.npz')
    for script in [BASE/'select_blend.py', CORE/'readback.py']:
        subprocess.run([os.environ['BLENDER'],'-b','--factory-startup','--disable-autoexec','-t','4','--python-exit-code','1','-P',str(script)],cwd=stage,check=True)
    db=bundles(stage);m,a,l=db
    need(l[:9]==load('readlayers.json')and l[9]==lay,'layer mismatch')
    need(l[1]==sorted(load('rt/manifest.json')['objects']),'EM layer drift')
    for item in ['readback.json','readback.npz']:
        need(digest(stage/item)==digest(item),'modified original buffer or metadata '+item)
    bad,details=audit(db,9,set(rec['selected']),typ,True)
    need(not bad,('new overlap in view 10',bad))
    qa=load(stage/'blender_check.json')
    need(not qa['external_libraries'] and digest(stage/'model.blend')==qa['sha256'],'unsigned extra copy')
    rec.update(added_layers=1,checked=details,candidate_file='review.blend',sha256=qa['sha256'],layers=qa['layers'],
               same_buffers=True,same_first_nine=True,radio_unchanged=True)
    # This file is our derived product. Never overwrite a user-modified copy.
    output=srcdir/'review.blend'
    if output.exists():
        old=load(srcdir/'review_view.json')
        need(digest(output)==old['sha256']and old['source_sha256']==rec['source_sha256'],'changed viewing copy')
        if dest.exists():
            prior=base/'history';prior.mkdir(exist_ok=True)
            backup=Path(tempfile.mkdtemp(dir=prior,prefix=site+'-'))/'receipts'
            dest.rename(backup)
            shutil.copy2(srcdir/'review_view.json',backup/'review.json')
            output.rename(backup/'model.blend')
    need(not dest.exists(),'unowned review folder')
    (stage/'model.blend').replace(output)
    (stage/'plan.npz').unlink()
    stage.rename(dest)
    need(digest('model.blend')==rec['source_sha256'] and digest(output)==rec['sha256'],'final file mismatch')
    return rec
def job(site):
    folder=ROOT/'batch'/site;os.chdir(folder)
    rec,lay,typ=prepare(site)
    # review.json is already the first pass ledger. Keep it immutable.
    target=folder/'review_view.json'
    signed=[digest(q)for q in ['model.blend','review.json','join.json','rt/manifest.json']]
    rec=build(site,rec,lay,typ);save(target,rec)
    need(signed==[digest(q)for q in ['model.blend','review.json','join.json','rt/manifest.json']],'first pass modified')
    print('LAYER10',site,len(rec['selected']),len(rec['withheld']),'clashes',len(rec['filtered_contacts']),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]or load(ROOT/'result.json')['scenes']:job(name)
