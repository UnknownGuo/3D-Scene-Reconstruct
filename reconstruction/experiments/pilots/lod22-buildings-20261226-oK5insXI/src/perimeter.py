"""Optional outline diagnostic. Camera consistency and nearby structural echoes, separately from fixed-support scores."""
from foundation import *
from rhythm import local,back
import structure,views,cv2
from scipy.spatial import cKDTree
def counts(xyz,rows,tol=.26):
    yes=np.zeros(len(xyz),'i');backward=yes.copy();front=yes.copy();seen=yes.copy()
    for r in rows:
        cam,_=views.read(r);h,w=cam['shape'];uv,z=views.project(cam,xyz);x,y=np.rint(uv).T
        valid=(x>=0)&(y>=0)&(x<w)&(y<h)&(z>0)
        ii=np.flatnonzero(valid);zz=cam['z'][y[valid].astype(int),x[valid].astype(int)]
        ok=(zz>0)&np.isfinite(zz);ii=ii[ok];dif=zz[ok]-z[ii]
        seen[ii]+=1
        yes[ii[abs(dif)<=tol]]+=1
        backward[ii[dif>.55]]+=1;front[ii[dif<-.55]]+=1
    return dict(yes=yes,beyond=backward,front=front,seen=seen)
def grid(c,A,R,*,points=None,frame_rows=None):
    P=sh.from_geojson(c['roof']);T=R['T'];dims=np.array(T['extent'])
    d= .04 if dims.max()<19. else .085
    limit=np.clip(dims.min()*.38,2.,4.5)
    u,v=np.meshgrid(np.arange(-limit,dims[0]+limit,d),np.arange(-limit,dims[1]+limit,d))
    uv=np.c_[u.ravel(),v.ravel()];xy=back(T,uv)
    z=structure.predict(R,xy)
    from scene import fused_cloud
    a=fused_cloud(c['site'])[0] if points is None else points
    raw=a[sh.contains_xy(P.buffer(limit+1.0),*a[:,:2].T)]
    xyz=np.c_[xy,z]
    rows=load('frames.json')['frames'] if frame_rows is None else frame_rows
    vote=counts(xyz,[r for r in rows if r['role']=='primary'])
    e=raw[:,2]-structure.predict(R,raw)
    near=raw[abs(e)<.29]
    dist=cKDTree(near[:,:2]).query(xy,k=2)[0][:,1]
    b=load('buildings.json')
    neighbors=sh.union_all([sh.from_geojson(s['roof'])for k,s in b.items() if k!=c['target'] and 'roof' in s and P.distance(sh.from_geojson(s['roof']))<limit+1.])
    taken=sh.intersects_xy(neighbors.buffer(.05),*xy.T)
    good=(vote['yes']>=2)&(vote['yes']>=vote['beyond'])
    weak=(vote['yes']==0)&(vote['beyond']>=2)
    support=(good | ((dist<.14) & ~weak)) & ~taken
    return dict(xyz=xyz,uv=uv,shape=u.shape,d=d,limit=limit,**vote,dist=dist,support=support,good=good,weak=weak,taken=taken,raw=raw)
def show(c,R,G,path):
    plt=open_fig()
    X=G['xyz'];d=G['d'];U=G['uv'];w=G['shape'];T=R['T'];B=G['raw']
    P=sh.from_geojson(c['roof']);pc=local(T,sh.get_coordinates(P))
    f,axx=plt.subplots(1,3,figsize=(16,5))
    for i,ax in enumerate(axx):
        if i<2:
            zz=G['support'] if i==0 else np.clip(G['yes']-G['beyond'],-4,4)
            ax.imshow(zz.reshape(w),extent=(*[U[:,0].min(),U[:,0].max()],*[U[:,1].min(),U[:,1].max()]),origin='lower',cmap='RdBu'if i else 'Greys',interpolation='none')
        else:
            ok=(B[:,2]>c['base']+1.35)&(B[:,2]<structure.predict(R,B)-.67)
            bb=local(T,B[ok]);ax.scatter(*bb.T,s=.25,c=B[ok,2])
        ax.set_aspect('equal');ax.plot(*pc.T,'r-',lw=1)
        ax.set_title(['support','agree minus beyond','vertical returns'][i])
    f.tight_layout();f.savefig(path,dpi=106);plt.close(f)
if __name__=='__main__':
    c,j,A=runtime();R=load('shape.json');G=grid(c,A,R)
    np.savez_compressed('perimeter.npz',**G)
    show(c,R,G,'perimeter.png')
