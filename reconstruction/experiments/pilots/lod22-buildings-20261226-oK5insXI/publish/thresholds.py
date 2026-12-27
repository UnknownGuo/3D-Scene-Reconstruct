"""Decompose threshold crossings from the real 01 and 08 geometry. No new RGB reads or optimisation."""
from foundation import *
from proof import parts,merged
from registered import Cameras,render,rays,measures,collapse
from audit import bundles
from collections import Counter
MODES=('primary','review')
HEIGHTS=(30,50,80)
def violations(summary):
    failed=[]
    for p in MODES:
        scores=summary.get(p)
        if not scores or not scores.get('actual',{}).get('n'):
            failed.append((p,None,None,None));continue
        n=scores['actual']['n']
        need(all(t['n']==n for t in scores.values()),'pixel denominator drift')
        for h in HEIGHTS:
            key='within'+str(h)
            for comparison in ('frozen','actual'):
                delta=scores['enabled'][key]-scores[comparison][key]
                if delta<0:failed.append((p,h,comparison,delta))
    return failed
def parts_at(db,k,layer):
    rows=parts(db,k,layer)
    cls=np.concatenate([np.full(len(f),1 if typ=='roof'else 2,dtype='i')for typ,v,f in rows])
    return (*merged(rows),cls)
def trace(cases,out):
    cams=Cameras()
    inv=load('inventory.json');db=bundles('.')
    store=load('display_book.json')
    need(store['binding']==digest('model.blend'),'unverified scene')
    for k,t in cases.items():
        c=inv[k];rows=cams.rows(c)
        expected=load(Path('objects')/k/'display_check.json')
        need(expected['summary']==store['entries'][k]['summary'],'outdated row')
        surfaces={name:parts_at(db,k,layer) for name,layer in [('actual',0),('enabled',7)]}
        crossings={mode:{str(h):Counter()for h in HEIGHTS}for mode in MODES}
        frames=[]
        for row in rows:
            cam,_=cams.read(row)
            y,x,z,inside=rays(c,cam)
            errors={};labels={};score={}
            for tag,(v,f,cls)in surfaces.items():
                depth,index=render(cam,v,f)
                e=depth[y,x]-z;ids=index[y,x];typ=np.where(ids<0,0,cls[ids])
                errors[tag]=e;labels[tag]=typ
                score[tag]=measures(abs(e))
            fscore=dict(role=row['role'],name=row['raw'],n=len(z),scores=score)
            frames.append(fscore)
            ref=expected['frames'][len(frames)-1]
            need(ref['name']==row['raw'] and ref['role']==row['role'] and ref['n']==len(z),'wrong frame')
            need(all(ref['scores'][s]==score[s] for s in score),'per frame mismatch')
            old,new=errors['actual'],errors['enabled']
            for h in HEIGHTS:
                o=abs(old)<=h/100.;n=abs(new)<=h/100.
                lost=o&~n;gain=~o&n;idnew=labels['enabled']
                case=crossings[row['role']][str(h)]
                case.update(dict(n=len(z),gained=int(gain.sum()),lost=int(lost.sum()),inner=int((lost&inside).sum()),
                    edge=int((lost&~inside).sum()),miss=int((lost&(idnew==0)).sum()),
                    roof=int((lost&(idnew==1)).sum()),wall=int((lost&(idnew==2)).sum()),
                    nearer=int((lost&(new<0)).sum()),farther=int((lost&(new>0)&np.isfinite(new)).sum())))
        actual=collapse(frames)
        for mode in MODES:
            need(all(expected['summary'][mode][s]==v for s,v in actual[mode].items()),'loss denominator mismatch')
            for h in HEIGHTS:
                q=crossings[mode][str(h)];tag='within'+str(h)
                need(q['lost']==q['inner']+q['edge']==q['roof']+q['wall']+q['miss']==q['nearer']+q['farther']+q['miss'],'unassigned lost ray')
                need(q['gained']-q['lost']==actual[mode]['enabled'][tag]-actual[mode]['actual'][tag],'crossing mismatch')
        t['transitions']=crossings
        print(load('scene.json')['site'],k,'80 cm review',dict(crossings['review']['80']),flush=True)
    used=load('consumed.json')
    need(all('image'not in v and used[n]['depth']==v['depth'] for n,v in cams.receipts.items()),'new or changed input')
    out['depth_receipts']=len(cams.receipts)
def run(name):
    path=ROOT/'batch'/name;os.chdir(path)
    c=load('join.json');scores=load('display_book.json')['entries']
    cases={k:dict(failed=violations(scores[k]['summary']),typ=z['alt'])for k,z in c.items()if z['alt']}
    failed={k:z for k,z in cases.items()if z['failed']}
    report=dict(name=name,binding=digest('model.blend'),pairs=cases,scope='Development view selection only. A lost pixel agreed in 01 and disagrees in 08. Edge = inside original XY footprint, within 0.25 m from edge. Hits use projected camera depth, not vertical distance.',depth_receipts=0)
    if failed:trace(failed,report)
    folder=ROOT/'checks'/'thresholds';folder.mkdir(exist_ok=True,parents=True)
    save(folder/(name+'.json'),report)
    print('REVIEW_LIMITS',name,len(cases),len(failed),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or load(ROOT/'result.json')['scenes']:run(s)
