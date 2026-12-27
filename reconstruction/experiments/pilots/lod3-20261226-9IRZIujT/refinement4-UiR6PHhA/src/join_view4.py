"""Matched before/after close-ups of actual fasteners in the fixed component coordinate system."""
from draw4 import scene,draw,webp
from fittings4 import axis,center
from ownership4 import read_release,read_assembly,write
from physical4 import unit,vertices,Z
from registry4 import *
import copy
import numpy as np
import cv2
cv2.setNumThreads(1)
def geometry(parts,indices,cut):
    use=[]
    for i in indices:
        p=copy.deepcopy(parts[i])
        if i>=cut:p['mat']='brass'
        use.append(p)
    return scene(dict(v=np.empty((0,3)),f=np.empty((0,3),'i'),mat=[]),[dict(parts=use)])
def view(o):
    f=o['fittings'];first=f['first_added'];parts=o['parts']
    if o['kind']=='door':
        rec=next(x for x in f['receipt']if x['role']=='pull_mount')
        use=list(rec['joins']);leaf,handle=[parts[i]for i in use]
        added=[x['part_index']for x in f['receipt'] if x['role']=='pull_mount'and x['joins']==use]
        look=unit(axis(handle,0)+axis(leaf)*.37+.13*Z)
        target=vertices(handle)
    else:
        rec=next(x for x in f['receipt']if x['role']=='guard_spacer')
        use=list(rec['joins']);ring,bar=[parts[i]for i in use]
        added=[rec['part_index']];strut=parts[added[0]]
        r=axis(bar);n=axis(ring)
        sign=np.sign((center(ring)-center(strut))@r)
        look=unit(np.cross(r,n)-sign*r*.26+n*.18)
        target=np.vstack([vertices(strut)+r*sign*.079,vertices(strut)-r*sign*.038])
    # Same orthographic camera. Display only the interfaces named in the contact table.
    panels=[]
    for extra in ([],added):
        g=geometry(parts,use+extra,first)
        scale=15.;p=target.mean(0)
        gg=((g[0]-p)*scale,*g[1:])
        picture,meta=draw(gg,(target-p)*scale,look,width=596,height=430,pad=1.29,aa=2.)
        panels.append(picture)
    need(np.count_nonzero(np.max(abs(panels[0].astype(float)-panels[1]),axis=2)>14)>420,'cannot see the repair')
    return np.hstack([panels[0],np.full((430,6,3),255,'u1'),panels[1]]),use,added
def make():
    out,seal=read_release('hardware');examples={}
    ledger=load(out/'fittings.json');folder=D/'docs'/'fittings';folder.mkdir(exist_ok=True)
    for key,rows in ledger['rows'].items():
        for r in rows:
            kind=r['kind']
            if kind in examples:continue
            m,h,obs=read_assembly(out,seal,key)
            obj=next(o for o in obs if o['id']==r['id'])
            panel,old,new=view(obj)
            dest=folder/(kind+'.webp');webp(dest,panel,1460)
            examples[kind]=dict(key=key,id=obj['id'],sha=digest(dest),original=old,added=new)
        if len(examples)==2:break
    need(len(examples)==2,'sample set')
    write(folder/'views.json',dict(source=digest(out/'locked.json'),rows=examples))
    print(examples)
if __name__=='__main__':make()
