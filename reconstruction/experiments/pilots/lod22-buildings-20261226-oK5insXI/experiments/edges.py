from perimeter import *
plt=open_fig()
fig,axs=plt.subplots(1,3,figsize=(15.4,5))
for idx,tag in enumerate(['tower','village','home']):
 os.chdir(ROOT/'runs'/tag)
 c,j,A=runtime();R=load('shape.json');G=dict(np.load('perimeter.npz'));B=G['raw'];T=R['T'];ll=G['limit'];U=G['uv']
 ax=axs[idx];D=G['d'];narrow=G['support']
 val=(G['yes']>=2).astype(float)-.6*G['weak']
 ax.imshow(val.reshape(G['shape']),extent=[U[:,0].min()-.5*D,U[:,0].max()+.5*D,U[:,1].min()-.5*D,U[:,1].max()+.5*D],origin='lower',cmap='Greys',alpha=.63,vmin=-1,vmax=1)
 P=sh.from_geojson(c['roof'])
 for k,t in load('buildings.json').items():
    if not 'roof'in t: continue
    Q=sh.from_geojson(t['roof']);pp=local(T,sh.get_coordinates(Q))
    if Q.distance(P)>ll+.3:continue
    ax.plot(*pp.T,'-' if k!=c['target'] else '--',c='tab:red' if k==c['target'] else 'tab:orange')
    if k!=c['target']:ax.text(*pp.mean(0),k)
 m=(B[:,2]>c['base']+1.35)&(B[:,2]<structure.predict(R,B)-.67)
 bb=local(T,B[m]);ax.scatter(*bb.T,s=.25,c='cyan')
 ax.set_aspect('equal');ax.grid(alpha=.22)
 ax.set_xlim(U[:,0].min(),U[:,0].max());ax.set_ylim(U[:,1].min(),U[:,1].max())
 ax.set_title(tag)
fig.tight_layout();fig.savefig(ROOT/'experiments'/'adjust.jpg',dpi=120)
