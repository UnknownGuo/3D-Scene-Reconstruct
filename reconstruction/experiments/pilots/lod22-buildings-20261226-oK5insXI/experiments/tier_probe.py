from foundation import *
from audit import *
from meshcraft import *
from collections import Counter
import networkx as nx
db=bundles(src(load('scene.json')['coarse']))
plt=open_fig()
fig,axs=plt.subplots(2,3,figsize=(14,9))
for k,ax in zip(['B002','B003','B004','B005','B006','B007'],axs.flatten()):
 c=load('objects/'+k+'/case.json');P=sh.from_geojson(c['roof'])
 U=np.load('objects/'+k+'/samples.npz')['U']
 A=np.load('job.json') if False else None
 v,f=part(db,k+'.core');w,h=part(db,k+'.roof');t=w[h];vv,ff=weld(np.vstack([t,v[f]]));M=tm.Trimesh(vv,ff,process=False)
 print(k,'z',c['z0'],'closed/Euler/bodies/self',M.is_volume,M.euler_number,M.body_count,len(checks.intersect(vv[ff].astype(float),vv[ff].astype(float),True)[0]))
 psh=sh.union_all(sh.polygons(t[:,:,:2]));print('shape',P.area,psh.area, 'covered roof tris',sum(sh.area(sh.polygons(t[:,:,:2]))))
 cloud=np.load(src(load('job.json')['cloud']))['xyz'] if k=='B002' else cloud
 offset=load('job.json')['offset']
 X=cloud-np.array(offset)
 ix=(X[:,2]>c['z0']-4)&(X[:,2]<c['z0']+4)&sh.contains_xy(P.buffer(1),*X[:,:2].T)
 xx=X[ix];ax.scatter(*xx[:,:2].T,s=1,c=xx[:,2]-c['z0'],cmap='turbo',vmin=-2,vmax=2.5)
 K=nx.Graph();K.add_edges_from(edges(f))
 for idx,sub in enumerate(nx.connected_components(K)):
    a=np.array(nx.cycle_basis(K.subgraph(sub))[0]);y=v[a];p=sh.Polygon(y[:,:2]);print(' ring',idx, round(float(np.mean(y[:,2])),2),round(p.area,2),round(p.difference(P).area,2))
    ax.plot(*p.exterior.xy,lw=1.3,c='black' if idx==0 else 'magenta')
 ax.set_aspect('equal');ax.set_title(k)
fig.tight_layout();fig.savefig(ROOT/'checks'/'bblock.png',dpi=98)
