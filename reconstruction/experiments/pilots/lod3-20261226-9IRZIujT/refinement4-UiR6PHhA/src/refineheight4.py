"""Resolve conflicts between sloping roof texture, low vents and raised structures.
Kept separate from the earlier low-profile trial and the common comparison lock.
"""
from registry4 import *
from ownership4 import write,read_release
from outline4 import lines
from parts import Assembly,Z
from rays4 import left,length,unit,corners
import math,copy
import numpy as np
def proposals(root,folder,k,initial,source,heights):
    local=heights['rows'].get(k,dict(checks={},raised=[]));accepted=[];denied=[]
    for r,t in zip(initial,source['items']):
        need(t['seq']==r['seq'],'unaligned optional candidates')
        if not r['accepted']:continue
        info=local['checks'].get(str(r['seq']),[])
        if r['accepted'][0]['role']=='ridge':
            for m in r['accepted']:accepted.append((t,m))
            continue
        need(len(info)==len(r['accepted']),'height coverage')
        def tall(z):
            p=z['relief']
            return p['delta']is not None and p['fraction']>=.55 and p['delta'][1]>.325
        high=sum(tall(p)for p in info)
        tilt=high>=2 and high*2>=len(info)
        for obj,extra in zip(r['accepted'],info):
            m=copy.deepcopy(obj);m['relative']=extra['relief'];m['depth_sha']=local['source']
            reason=None
            if m['role']=='hood':
                if tilt or tall(extra):reason='height contradicts low mounting'
                else:
                    rel=m['relative'];measured=rel['delta'] is not None and rel['fraction']>.55
                    m['seat_rise']=float(np.clip(rel['delta'][2]if measured else m['height'],.115,.26))
                    m['rise_source']='local upper support of MVS, clamped to hood prior' if measured else 'low profile prior'
            if m['role']=='light':
                f=folder/t['file'];need(digest(f)==t['sha'],'frame bytes')
                with np.load(f)as images:edges=lines(t,m,images['pix'],images['valid'])
                m['parallel_sides']=edges
                good=sum(v['valid']for v in edges)
                votes={o['source']for o in t['hints']if o['confidence']>=80 and o['kind']=='skylight'}
                if good<2 and not(good>=1 and len(votes)>=2 and len(m['frame_ids'])>=3):
                    reason='low support along both long edges'
                if tall(extra):reason='high vertical relief contradicts rooflight'
            if reason:denied.append(dict(seq=t['seq'],measurement=m,reason=reason))
            else:accepted.append((t,m))
    for i,r in enumerate(local['raised']):
        m=r['measurement']
        if not m:continue
        t=dict(role='high_cap',seq=10000+i,step=r['step'],file=r['file'],sha=r['sha'],frames=r['frames'],hints=r['hint']['hints'],U=r['U'])
        accepted.append((t,dict(m,depth_sha=local['source'],measured_box=r['hint'],interpretation='compact raised cap; use, sleeve and cowl geometry inferred')))
    return accepted,denied
def peaked(a,C,U,V,w,h,rise):
    ring=[np.r_[p,C[2]] for p in corners(C[:2],U[:2],w,h)]
    v=np.vstack([ring,ring+Z[None,:]*.018,C+Z*(rise+.018)])
    faces=[[0,2,1],[0,3,2]]
    for i in range(4):
        j=(i+1)%4;faces.extend([[i,j,4+j],[i,4+j,4+i],[4+i,4+j,8]])
    pos=v.mean(0)
    a.parts.append(dict(name='folded_hood',mat='steel',pos=pos,rotation=np.eye(3),size=np.ptp(v,0),
                        vertices=v-pos,triangles=faces,shape='mesh',source='inferred',basis='prior'))
def upright(t,m,g,conform):
    # Independent dimensions per unit and relative height avoid laying a low box inside a taller cap.
    c=np.array(m['center']);u=np.array(t['U'])
    theta=np.radians(m['angle']);u=np.cos(theta)*u+np.sin(theta)*left(u)
    U=np.r_[u,0.];V=np.r_[left(u),0.];w,h=map(float,m['dims'])
    shape='round' if np.median([p['fill']for p in m['individual']])<.685 else 'folded'
    if shape=='round':w=h=math.sqrt(w*h)*.95
    need(min(w,h)>.213 and max(w,h)<1.0 and max(w,h)/min(w,h)<1.51,'unresolved cap proportions')
    base,gap=conform(g,corners(c,u,w*1.095,h*1.095),'apron','metal',.013)
    height=base['vertices'][:len(base['vertices'])//2,2]+base['pos'][2]
    need(np.ptp(height)<.195,'steep or uneven base')
    peak=float(m['profile']['top']);need(.295<peak<1.65,'no localized vertical component')
    zz=float(max(height))
    rise0=m['altitude']-zz
    need(abs(rise0-peak)<.56,'absolute and relative height conflict')
    lift=float(.75*peak+.25*np.clip(rise0,peak-.18,peak+.18))
    roof_pitch=min(.082,.11*min(w,h)) if shape=='folded'else .018
    ledge=zz+lift-roof_pitch-.018
    stem=ledge-.058
    shaft,gap2=conform(g,corners(c,u,w*.72,h*.72),'shaft','metal',.018,flat=stem)
    a=Assembly('raised_hood',dict(attachment='fitted upright with continuous flashing, sleeve, air gap and cap',shape_prior=shape,
          seat_error=max(gap,gap2),width=w,depth=h,depth_rise=peak,rise=lift,upper_prior=roof_pitch))
    a.parts.extend([base,shaft])
    C=np.r_[c,ledge];n=Z
    if shape=='folded':
        a.box('drop_edge','steel',C-.06*n,U,V,w*.821,h*.821,.023,True)
        a.box('vent_slot','dark',C-.027*n,U,V,w*.684,h*.684,.061,True)
        peaked(a,C,U,V,w,h,roof_pitch)
    else:
        a.rod('drop_edge','steel',C-.071*n,C-.049*n,w*.429,True)
        a.rod('vent_slot','dark',C-.058*n,C+.003*n,w*.346,True)
        a.rod('round_cowl','steel',C,C+.036*n,w*.5,True)
    return a
def assemble(src,label):
    from lowmesh4 import process
    process(src,label,check_height=True)
if __name__=='__main__':assemble(*sys.argv[1:3])
