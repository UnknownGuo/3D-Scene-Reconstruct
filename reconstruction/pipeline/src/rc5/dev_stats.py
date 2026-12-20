from common import *
from vote3d import masks
def stats(s):
 root=work(s);sp=load(root/'split.json');n=sp['dev']+sp['extra'];pairs=[]
 for j,name in enumerate(n):
  q=np.load(root/'seg'/(Path(name).stem+'.npz'));dets=json.loads(str(q['dets']))
  a=masks(tuple(q['rgb_shape'][:2]),dets);b=masks(tuple(q['rgb_shape'][:2]),dets,False)
  pairs.append(dict(name=name,extra=j>=len(sp['dev']),masks=sum('mask' in d for d in dets),cap_removed=sum('mask' in d and not d['cap5'] for d in dets),changed_pixels=(a!=b).sum()))
 save(root/'cap.json',pairs)
 print(s,sum(q['cap_removed'] for q in pairs),sum(q['changed_pixels'] for q in pairs))
for s in SITES:stats(s)
