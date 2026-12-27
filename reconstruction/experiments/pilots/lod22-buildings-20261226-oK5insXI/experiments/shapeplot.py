from roofplanes import *
p=open_fig()
f,axs=p.subplots(3,2,figsize=(14,11))
for i,case in enumerate(['village','tower','home']):
 os.chdir(ROOT/'runs'/case)
 c,j,A=runtime();P=sh.from_geojson(c['roof']);U=A['U'];F=A['fold'];R=load(ROOT/'experiments'/(case+'_initial.json'));X=A['raw']
 for a,(q,ax) in enumerate(zip([U,X],axs[i])):
    uv=local(R['T'],q);pp=local(R['T'],sh.get_coordinates(P))
    e=q[:,2]-surface(R['planes'],q).min(1)
    m=(e>-.85)&(e<1.4)
    ax.plot(*pp.T,'k',lw=.8)
    cs=ax.scatter(*uv[m].T,c=e[m],cmap='RdBu_r',s=(26 if i<2 else 4) if a==0 else (2 if i<2 else .05),vmin=-.28,vmax=.28)
    ax.set_aspect('equal')
    ax.set_title(case+[' / U',' / Raw'][a])
    f.colorbar(cs,ax=ax)
f.tight_layout()
f.savefig(ROOT/'experiments'/'resid.jpg',dpi=120)
