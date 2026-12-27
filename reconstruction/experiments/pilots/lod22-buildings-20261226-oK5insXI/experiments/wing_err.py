from hipset import *
fig,axs=open_fig().subplots(3,2,figsize=(12,8.2))
for j,k in enumerate(['B095','B090','B097']):
    d=ROOT/'batch/plymouth/objects'/k
    r=load(ROOT/'checks'/('plymouth'+k+'.json'));X=np.load(d/'samples.npz')['U'];u=local(r['T'],X)
    z=X[:,2];H=predict(r,X);diff=z-H;L=labels(r,X)
    M=surface(r['planes'],X);near=abs(M-z[:,None]).min(1)<.17
    print(k,'low/hi',int((diff<-.3).sum()),int((diff>.3).sum()),'near active',np.mean(near), 'quantile',np.percentile(abs(M-z[:,None]).min(1),[90,95]))
    for i,q in enumerate([diff,L]):
        ax=axs[j,i]
        ax.scatter(*u.T,c=q,cmap='RdBu_r' if i==0 else 'tab20',s=4,**({'vmin':-.75,'vmax':.75} if i==0 else {}));ax.set_aspect('equal')
        ax.set_title(k+'   '+('data - proposed'if i==0 else 'patches'))
        if i==1:
            for p in np.unique(L):
                mask=L==p
                ax.text(*np.median(u[mask],axis=0),str(p),fontsize=10)
fig.tight_layout();fig.savefig(ROOT/'checks'/'wing_error.png')
