from foundation import *
from rhythm import local
plt=open_fig()
a=[('plymouth',['B095','B090','B097','B147','B067']),('village_farm',['B082','B069','B084','B053','B083']),('industrial',['B047','B048','B049','B050']),('b_block',['B012','B001','B004','B010'])]
for site,keys in a:
    d=ROOT/'batch'/site;inv=load(d/'inventory.json')
    fig,axs=plt.subplots(len(keys),3,figsize=(14,len(keys)*2.9),squeeze=False)
    for k,ax in zip(keys,axs):
        p=sh.from_geojson(inv[k]['roof']);u=np.load(d/'objects'/k/'samples.npz')['U'];z=u[:,2];zmin,zmax=np.quantile(z,[.03,.98])
        xy=u[:,:2]@axes(p);lo=xy.min(0);xy-=lo
        for j,(x,y) in enumerate([(xy[:,0],xy[:,1]),(xy[:,0],z),(xy[:,1],z)]):
            ax[j].scatter(x,y,c=z,s=2.2,cmap='turbo',vmin=zmin,vmax=zmax)
            ax[j].tick_params(labelsize=7)
        ax[0].set_title(k+'  '+str(len(u))+' cells',fontsize=8)
        ax[0].plot(*(sh.get_coordinates(p)@axes(p)-lo).T,c='#13294B',lw=.75)
        ax[0].set_aspect('equal')
        for j in [1,2]:ax[j].set_ylim(zmin-.45,zmax+.45)
    fig.tight_layout();fig.savefig(ROOT/'checks'/(site+'_defects.png'),dpi=106);plt.close(fig)
