"""Synthetic geometry unit tests, not observations: reject penetration and containment."""
import runpy,numpy as np
from pathlib import Path
A=runpy.run_path(str(Path(__file__).with_name('apply.py')))
v=np.array([[x,y,z]for z in (0.,1.) for y in (0.,1.) for x in (0.,1.)]);f=np.array([[0,1,2],[1,2,3],[4,5,6],[5,6,7],[0,1,4],[1,4,5],[2,3,6],[3,6,7],[0,2,4],[2,4,6],[1,3,5],[3,5,7]],int)
solid=np.concatenate([v,v+[4.,4.,0.]]);faces=np.concatenate([f,f+8]);bb=A['bounds'](solid);obs=([solid],bb[None],['synthetic'],[faces],{})
box=np.array([[1.8,1.8,.2],[2.2,2.2,.8]]);assert A['near'](box,obs[1]).size==1
check=A.get('free_box',lambda *args:False)
assert check(box,obs,0), 'prism between unrelated connected components was rejected by broad phase'
assert not check(np.array([[.1,.1,.1],[.2,.2,.2]]),obs,0), 'inside a closed solid'
assert not check(np.array([[.9,.2,.1],[1.5,.5,.5]]),obs,0), 'direct penetration'
assert not check(np.array([[1.002,.1,.1],[1.004,.3,.5]]),obs,0), 'margin'
print('PASS empty space, containment, intersection, margin')
