"""Primary-only independent checks for projection ambiguity and height. No review rays."""
from ownership4 import read_release,read_assembly,write
from physical4 import vertices,Surface
from rays4 import Roof,left,unit,length
from registry4 import *
import numpy as np
import cv2
cv2.setNumThreads(1)
def relative(r,center,radius):
    yy,xx=np.where(r.mask)
    v=np.c_[xx,yy]*r.s
    d=length(v-r.local(center))
    dz=r.dz[yy,xx];use=(r.d['counts'][yy,xx]>=2)&np.isfinite(dz)
    inside=dz[(d<radius)&use];outer=dz[(d>radius+.29)&(d<radius+.82)&use]
    n=max(1,int(np.count_nonzero(d<radius)))
    if len(inside)<10 or len(outer)<36:return dict(n=len(inside),fraction=len(inside)/n,delta=None)
    q=np.percentile(inside,[10,50,90]);around=np.percentile(outer,[10,50,90])
    return dict(n=len(inside),fraction=len(inside)/n,delta=q-around[1],elevation=q,adjacent=around)
def measure(label):
    release,seal=read_release(label);ledger=load(release/'additions.json');rows={};chips=[]
    for k in ledger['accepted']:
        m,geometry,obs=read_assembly(release,seal,k);r=Roof(DATA/k)
        for o in obs:
            if o['kind']not in ('low_hood','rooflight'):continue
            uid=k+'/'+o['id']
            q=o['evidence'];z=q['measurement']
            src=D/'extra/hardware'/k;b=load(src/'observations.json');t=b['items'][q['survey_entry']]
            c=np.array(t['center'])+z['xy'][0]*np.array(t['U'])+z['xy'][1]*left(np.array(t['U']))
            info=relative(r,c,z['diameter']*.44 if 'diameter' in z else min(z['dimensions'])*.39)
            out='none'if info['delta']is None else ' '.join('%.2f'%v for v in info['delta'])
            rec=dict(geometry=seal['keys'][k]['geometry'],survey=digest(DATA/k/'surface.npz'),relief=info)
            rows[uid]=rec
            vm='%.2f'%z.get('height',.065)
            print(uid,vm,'valid %.2f'%info['fraction'],out,flush=True)
            take=sorted(z['positions'],key=lambda j:-b['frames'][j]['dir'][2])
            with np.load(src/t['file'])as d:images=d['pix'][take,z.get('layer',0)]
            uv=np.rint(np.asarray(t['half'])+np.asarray(z['xy'])/t['step']).astype(int)
            half=round((.62 if 'diameter'in z else .92)/t['step'])
            panels=[]
            for shot in images[:3]:
                p=cv2.copyMakeBorder(shot,half,half,half,half,cv2.BORDER_CONSTANT,value=(0,0,0))
                image=cv2.resize(p[uv[1]:uv[1]+2*half,uv[0]:uv[0]+2*half],(124,124),interpolation=cv2.INTER_CUBIC)
                panels.append(image)
            while len(panels)<3:panels.append(np.zeros_like(panels[0]))
            pic=cv2.copyMakeBorder(np.hstack(panels),0,24,0,3,cv2.BORDER_CONSTANT,value=(24,24,24))
            cv2.putText(pic,k[:2]+uid[-10:]+' '+out,(5,len(pic)-6),cv2.FONT_HERSHEY_SIMPLEX,.47,(238,230,198),1,cv2.LINE_AA)
            chips.append(pic)
    while len(chips)%3:chips.append(np.zeros_like(chips[0]))
    for n in range(0,len(chips),15):
        need(cv2.imwrite(str(D/'docs'/('localized'+str(n//15)+'.jpg')),np.vstack([np.hstack(chips[j:j+3])for j in range(n,min(len(chips),n+15),3)])),'display')
    write(D/'docs'/('relative_'+label+'.json'),dict(lock=digest(release/'locked.json'),rows=rows))
if __name__=='__main__':measure(sys.argv[1])
