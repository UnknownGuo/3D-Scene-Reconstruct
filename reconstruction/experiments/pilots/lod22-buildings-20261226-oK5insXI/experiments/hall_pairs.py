from foundation import *
from rhythm import local
from bays import addtrend,mask
plt=open_fig()
f,ax=plt.subplots(2,2,figsize=(13.8,9))
for i,k in enumerate(['B045','B046']):
 d=Path('objects')/k;R=load(d/'fit.json');U=np.load(d/'samples.npz')['U']
 u,v=local(R['T'],U).T;z=U[:,2];r=z-addtrend(R,u,v)
 ax[i,0].scatter(u,v,c=r,cmap='turbo',s=1,vmin=-.25,vmax=1.25)
 for box in R['parts']+R['optional']:
    X=box['x'];Y=box['y']
    ax[i,0].plot([X[0],X[1],X[1],X[0],X[0]],[Y[0],Y[0],Y[1],Y[1],Y[0]],'-',color='red'if box['support']<.58 else 'black',lw=.8)
 ax[i,0].set_title(k)
 m=mask(u,R['columns'],.5)
 ax[i,1].scatter(v[m],z[m],c=r[m],s=.9,cmap='turbo',vmin=-.25,vmax=1.25)
 ax[i,1].plot(*[np.array(R['cross'][0]),np.array(R['cross'][1])+np.median(R['along'][1])],lw=1,c='black')
 print(k,np.round(R['troughs'],2),[(t['kind'],t['row'],t['col'],round(t['support'],2))for t in R['optional']])
f.tight_layout();f.savefig(ROOT/'checks'/'pair_bays.jpg',dpi=113)
