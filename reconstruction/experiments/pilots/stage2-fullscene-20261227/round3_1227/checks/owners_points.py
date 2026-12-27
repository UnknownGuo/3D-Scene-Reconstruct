from core import *
import sys,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,'arch');import arch as A
X=Path(__file__).resolve().parents[1];dst=X/'assess8'/sys.argv[1];dst.mkdir(exist_ok=False);P=X/'private/facades';V=load(P/'manifest.json');cv2.setNumThreads(1)
for s in sites:
 if not any(q['pairs']and q['site']==s for q in V.values()):continue
 cs,obs=A.reopen(s,Path('arch/samples'));rows=[];points={};seen={}
 for b in A.buildings(s):
  k=s+'/'+b.id;r=V[k]
  if not r['pairs']:continue
  g=next(g for g in b.groups if g.role==r['role'] and g.key==r['group']);assert g.faces.tolist()==r['faces'] and b.obj['tri_sha256']==r['tri'];a,idx,data=obs(b,g);z=a.xyz;sel=np.linspace(0,len(z)-1,min(3400,len(z)),dtype=int);z=z[sel]
  for j,pair in enumerate(r['pairs']):
   assert sha(P/pair['file'])==pair['sha'];seq=pair['seq'];assert len(set(seq))==2;ix=[list(idx).index(i) for i in seq];assert [cs[i]['name']for i in seq]==pair['names'];cam=[]
   for h,i in enumerate(seq):
    if i not in seen:seen[i]=sha(A.photo(cs[i])[0])
    assert cs[i]['role']=='modeling' and seen[i]==pair['frames'][h];cam.append(np.asarray(cs[i]['C']).tolist())
   t=A.unit(np.stack([cs[i]['C']-z for i in seq]));val=(abs(data['dz'][ix][:,sel])<(.35 if g.role=='roof' else .51))&((t@g.n)>.45);good=val.all(0)&(np.degrees(np.arccos(np.clip((t[0]*t[1]).sum(1),-1,1)))>=10.);tag=b.id+'_'+str(j);points[tag]=z[good];assert len(z)==pair['tested'] and int(good.sum())==pair['n'];rows.append(dict(k=k,j=j,tag=tag,cam=cam,entity=b.id,faces=r['faces'],group=r['group'],tested=pair['n'],total=len(z),angles=pair['names'],source=pair['sha']))
 np.savez_compressed(dst/(s+'.npz'),**points);save(dst/(s+'.json'),dict(meta=rows,digest=sha(dst/(s+'.npz')),photo=sha(P/'manifest.json')));print('PREP',s,len(rows),len(seen),flush=True)
