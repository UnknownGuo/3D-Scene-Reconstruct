"""Reproject every building from the saved optional scene or 01 if no optional copy exists."""
from foundation import *
from registered import Cameras,collapse,render,rays,measures
from audit import bundles
from proof import merged,parts
from thresholds import MODES,HEIGHTS
def site(name):
    folder=ROOT/'batch'/name;os.chdir(folder)
    choice=load('review_view.json')
    if choice['candidate_file']:
        store=ROOT/'checks/review'/name
        db=bundles(store)
        layer=9;file=choice['candidate_file']
        need(digest(file)==load(store/'blender_check.json')['sha256']==choice['sha256'],'unsigned copy')
    else:
        db=bundles(folder);layer=0;file='model.blend'
        need(digest(file)==choice['source_sha256'],'unsigned model')
    c=load('inventory.json');book=load('display_book.json')['entries'];report={};cams=Cameras()
    for k,b in c.items():
        if b['category']!='building':continue
        rows=cams.rows(b);trial=[]
        v,f=merged(parts(db,k,layer))
        ref=book[k];role='enabled' if k in choice['selected']else'actual'
        if rows:
            prior=load(Path('objects')/k/'display_check.json')['frames']
            need(len(rows)==len(prior),'changed view count')
        for i,r in enumerate(rows):
            cam,_=cams.read(r);y,x,z,_=rays(b,cam)
            depth,ix=render(cam,v,f);sc=measures(abs(depth[y,x]-z));rc=prior[i]
            need(r['role']==rc['role']and r['raw']==rc['name']and len(z)==rc['n']and sc==rc['scores'][role],'changed score '+k)
            trial.append(dict(role=r['role'],name=r['raw'],n=len(z),scores=dict(mixed=sc)))
        q=collapse(trial)
        for tag in MODES:
            original=ref.get('summary',{}).get(tag,{})
            need(q[tag].get('mixed')==original.get(role),'reprojection mismatch '+name+'/'+k)
        report[k]=dict(active=role,frames=trial,summary=q)
        if len(report)%20==0:print('SCORED',name,len(report),flush=True)
    actual=load('consumed.json')
    need(all('image'not in v and actual[n]['depth']==v['depth']for n,v in cams.receipts.items()),'unregistered camera')
    out=dict(scene=name,file=file,layer=layer+1,digest=digest(file),checked=report,development_only=True)
    save(ROOT/'checks/thresholds'/(name+'-reprojected.json'),out)
    print('REPROJECTED',name,len(report),flush=True)
    return out
def verify(force=False):
    result=load(ROOT/'result.json');summary=load(ROOT/'checks/view10_scores.json')
    seen=[];scores={};bindings={}
    for name in result['scenes']:
        path=ROOT/'checks/thresholds'/(name+'-reprojected.json')
        s=site(name)if force or not path.exists()else load(path)
        d=ROOT/'batch'/name
        need(s['scene']==name and s['digest']==digest(d/s['file']),'different file')
        need(s['layer']==(10 if summary['sites'][name]['viewing_file'] else 1),'wrong view')
        required=load(d/'display_book.json')['entries']
        allowed=set(summary['sites'][name]['selected'])
        need(set(s['checked'])==set(required),'incomplete inventory')
        bindings[name]=dict(source=s['digest'],projection_receipt=digest(path))
        for k,v in s['checked'].items():
            chosen='enabled'if k in allowed else 'actual'
            need(v['active']==chosen and collapse(v['frames'])==v['summary'],'incorrect assignment or aggregation')
            for p in MODES:
                need(v['summary'][p].get('mixed')==required[k].get('summary',{}).get(p,{}).get(chosen),'stored match failed')
            seen.append(v)
    need(len(seen)==result['buildings'],'incomplete scene coverage')
    for p in MODES:
        sub=[v['summary'][p]['mixed']for v in seen if v['summary'][p]and v['summary'][p]['mixed']['n']]
        n=sum(v['n']for v in sub);hit=[sum(v['within'+str(h)]for v in sub) for h in HEIGHTS]
        q=summary[p]
        need(q['n']==n and q['mixed']['within']==hit and q['buildings']==len(sub),'independent cumulative count')
        scores[p]=dict(rays=n,buildings=len(sub),within=hit)
    save(ROOT/'checks/view10_reprojected.json',dict(results=scores,sources=bindings,development_only=True))
    print('APPROVED_DISPLAY_COMBINATION',len(seen),scores)
if __name__=='__main__':verify('--force'in sys.argv[1:])
