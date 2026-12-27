import os,sys,json,numpy as np,shapely as sh
sys.path.append(os.environ['MATSITE'])
import matplotlib.pyplot as plt
from pathlib import Path
g=Path(os.environ['G']);p=Path(os.environ['P']);e=Path(os.environ['E'])/'inputs'
a=np.load(e/'base.npz');j=json.load(open(g/'job.json'))
X=np.load(p/j['cloud'])['xyz'].astype(float)-j['offset']
U=(X[:,:2]-a['cen'])@a['basis']+a['half'];idx=np.all((U>=-2)&(U<2*a['half']+2),1)
u,v=U[idx].T;z=X[idx,2];print('raw',len(z),np.percentile(z,[0,1,2,5,10,25,50,75,90,95,98,99,99.9,100]));print('used',np.percentile(a['xyz'][:,2],[0,1,5,25,50,75,90,95,99,100]))
np.savez_compressed('experiments/raw.npz',u=u,v=v,z=z,xyz=X[idx],xy=U[idx])
fig,ax=plt.subplots(2,2,figsize=(15,11),gridspec_kw={'height_ratios':[1.45,1]})
for i,(x,y,w) in enumerate([(u,v,z),(*((a['xy']+a['half']).T),a['xyz'][:,2])]):
 t=ax[0,i];h=t.scatter(x,y,c=w,s=.47,cmap='turbo',vmin=7.5,vmax=9.8);t.axis('equal');fig.colorbar(h,ax=t,shrink=.6);t.set_title(['All MVS','Coarse sampled'][i]);t.grid(alpha=.2)
for t,x in zip(ax[1],[u,v]):
 t.scatter(x,z,s=.05,alpha=.18);t.set_ylim(6.3,11.4);t.set_xticks(np.arange(0,max(x),4));t.grid(alpha=.2)
fig.tight_layout();fig.savefig('experiments/map.jpg',dpi=105)
