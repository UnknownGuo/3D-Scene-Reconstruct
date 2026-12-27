"""Decompose change in original flagged rays. Do not relabel geometry or change the original gate."""
from core import *
from collections import Counter
R=Path('ground_d');res={};cnt=Counter()
for s in sites:
 refs=(R/'reference_rays/round1'/s,R/'out'/s/'rays');base=load(P/'work/lines'/s/'rays.json');kind=base['kind'].index('background');parts=[];states=[]
 for path in refs:
  a=load(path/'results.json');h=a['candidates']['background'];req(a['observations']==sha(P/'work/lines'/s/'rays.json') and a['script']==sha(P/'src/check_clearance.py')and h['rays']==base['background_stable'],'source drift');states.append(h)
  with np.load(path/'hits.npz') as hits:
   keep=hits['type']==kind;ix=hits['index'][keep];c=hits['confirmed'][keep];infer=hits['source'][keep]!=0;z=hits['z_gap'][keep]>2.;req(np.all(np.diff(ix)>0) and len(ix)==h['early'] and int((c&infer).sum())==h['dual_view']and int((c&infer&z).sum())==h['repeat_gt2m_vertical'],'emitter drift');parts.append([ix,c,infer,z])
 (ia,ca,fa,ha),(ib,cb,fb,hb)=parts;qa=ia[ca&fa];qb=ib[cb&fb];new=np.setdiff1d(qb,qa,assume_unique=True);rg=np.isin(new,ia[~ca]);dn=np.isin(new,ia[ca&~fa]);no=~np.isin(new,ia);req(np.all(rg.astype(int)+dn+no==1),'decomposition');dd=dict(rays=states[1]['rays'],old=len(qa),new_total=len(qb),common=len(np.intersect1d(qa,qb)),lost=len(np.setdiff1d(qa,qb)),fresh=len(np.setdiff1d(ib,ia)),oldonly=len(np.setdiff1d(ia,ib)),new=int(no.sum()),downgrade=int(dn.sum()),regroup=int(rg.sum()),newHigh=len(np.setdiff1d(ib[cb&fb&hb],ia)),unfiltered_old=int(ca.sum()),unfiltered_new=int(cb.sum()),above2_old=int((ca&ha).sum()),above2_new=int((cb&hb).sum()))
 out=Path('audit/changes6');out.mkdir(exist_ok=True);dst=out/(s+'.npz');req(not dst.exists(),'duplicated work');np.savez_compressed(dst,new_early_confirmed=new[no],observed_to_estimated=new[dn],new_confirmation=new[rg],dropped=np.setdiff1d(qa,qb),retained=np.intersect1d(qa,qb),fresh_above2=np.setdiff1d(ib[cb&fb&hb],ia));cnt.update(dd);res[s]={**dd,'digest':sha(refs[1]/'hits.npz'),'old_digest':sha(refs[0]/'hits.npz'),'ids':sha(dst)};print(s,dd,flush=True)
print('all',dict(cnt));save(Path('audit/change6.json'),dict(code=sha(__file__),cases=res,totals=cnt))
