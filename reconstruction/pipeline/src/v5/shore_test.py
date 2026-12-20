"""Change one factor at a time on untouched prior masks, retaining both results."""
from water import *
def run(s):
 src=P/'releases/v5-01/before_shore'/s
 a=np.load(src/'water.npz');p=np.load(src/'plane.npz')
 before=a['w'];stage=before.copy();final=before.copy()
 for b in load(src/'water.json')['bodies']:
  n=b['number'];ras=a['body_'+str(n-1)]
  vis,wet,clash,sam,ade,occ,support=ras.transpose(2,0,1)
  m=a['body']==n
  veto=shore(vis,wet,support,p['good'],p['z'],b['level'])&m
  stage[veto]=0;final[veto]=0
  if not b['temporary']:final[enclosed(m&~veto,p['good'],ras)&(before==0)]=4
 intermediate=final.copy()
 for b in load(src/'water.json')['bodies']:
  n=b['number'];ras=a['body_'+str(n-1)]
  final[(a['body']==n)&(ras[:,:,1]<2)&(final==4)]=0
 assert np.array_equal(before==2,final==2)
 checks=load(P/'configs/v5/review.json')[s]
 report=[]
 for mat in [before,stage,intermediate,final]:
  r=dict(temporary=int((mat==4).sum()),strong=int((mat==2).sum()))
  if 'crest_line_from_south' in checks:
   x,y=checks['crest_line_from_south'];r['crest']=int((mat[x*2:y*2]>0).sum())
  report.append(r)
 print(s,report);save(src/'one_factor.json',report)
 np.savez_compressed(src/'factor.npz',before=before,protected=stage,enclosed=intermediate,final=final)
if __name__=='__main__':
 for s in sites:run(s)
