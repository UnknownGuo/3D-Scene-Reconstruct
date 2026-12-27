from foundation import *
from PIL import Image,ImageDraw
plt=open_fig()
fig,axs=plt.subplots(3,3,figsize=(13,10))
for J,case in enumerate(['tower','home','village']):
 p=ROOT/'runs'/case; frames=load(p/'frames.json')['frames']; c=load(p/'case.json')
 allim=Image.new('RGB',(4*330,3*205),'#333333')
 dra=ImageDraw.Draw(allim)
 for i,r in enumerate(frames[:7]+[r for r in frames[7:] if r['role']=='review']):
  im=Image.open(p/'frames'/r['role']/(r['id']+'.png'));im.thumbnail((325,181))
  x=330*(i%4);y=205*(i//4)
  allim.paste(im,(x,y))
  dra.text((x+5,y+181),r['id'][-6:]+' '+r['role'],fill='white')
 allim.crop((0,0,1320,(i//4+1)*205)).save(ROOT/'experiments'/(case+'.jpg'),quality=91)
 A=np.load(p/'samples.npz');U=A['U'];W=A['raw'];P=sh.from_geojson(c['roof']); Q=sh.from_geojson(c['wall']); z=c['z0']
 B=W[sh.intersects_xy(P,*W[:,:2].T)]
 print(case, 'center',P.centroid,'nominal',z, 'base',c['base'], 'raw',W.shape, 'diff from base height roof bins',np.round(np.quantile(U[:,2]-z,[0,.05,.25,.5,.75,.95,1]),2),'raw',np.round(np.quantile(B[:,2]-z,[0,.05,.25,.5,.75,.95,1]),2))
 ax,ax1,ax2=axs[J]
 zz=U[:,2]-z;lo,hi=np.quantile(zz,[.025,.985])
 ax.plot(*P.exterior.xy,'k-');ax.plot(*Q.exterior.xy,'r--')
 co=ax.scatter(*U[:,:2].T,c=zz,cmap='turbo',s=26 if J!=1 else 2,vmin=lo,vmax=hi)
 fig.colorbar(co,ax=ax);ax.axis('equal');ax.set_title(case)
 for d,aa in enumerate([ax1,ax2]):
  aa.scatter(W[:,d],W[:,2],s=.04,c='gray',alpha=.6);aa.scatter(U[:,d],U[:,2],c=zz,cmap='turbo',s=1,vmin=lo,vmax=hi)
  aa.set_ylim(min(c['base'],U[:,2].min())-1,B[:,2].max()+.5)
  aa.set_title('xyz'[d])
fig.tight_layout()
fig.savefig(ROOT/'experiments'/'xyz.jpg',dpi=116)
