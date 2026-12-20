"""Display only, extend category colours from the old surface; never infer water or change class truth."""
from land import *
from common import Scene,decode,groupfile
from finalize import strip
from build3 import meshes
from geo import test_ground
from structure import seams
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def fill(m,known,cat):
    i,j=np.where(m);N=len(i);index=np.full(m.shape,-1,int);index[i,j]=np.arange(N)
    R=i[:,None]+[-1,1,0,0];C=j[:,None]+[0,0,-1,1]
    nb=index[R,C];ok=known[R,C];a,b=np.nonzero(nb>=0)
    A=coo_matrix((np.r_[((nb>=0)|ok).sum(1)+1e-7,-np.ones(len(a))],(np.r_[np.arange(N),a],np.r_[np.arange(N),nb[a,b]])),shape=(N,N))
    votes=spsolve(A.tocsr(),np.c_[tuple(((cat[R,C]==k)&ok).sum(1) for k in [2,4,5])])
    winner=np.array([2,4,5])[votes.argmax(1)]
    winner[votes.max(1)<.42]=0
    out=np.zeros_like(cat);out[i,j]=winner
    return out
def run():
    a=inputs();g=a['g'];f=a['f']
    s=Scene();s.work=Path('browse/work/A')
    m=np.load(s.work/'display.npz')['mask']
    terrain=dict(np.load(s.work/'ground.npz'))
    prior=np.load('work/A/ground.npz')
    original=terrain['cat'].copy()
    domain=m|((prior['cat']==0)&prior['domain']&~a['water'])
    category=fill(domain,f['domain']&np.isin(f['cat'],[2,4,5]),f['cat'])
    mask=m&(original==0)&(category!=0)
    terrain['cat'][mask]=category[mask]
    before_z=np.load(s.work/'floor.npz')['z']
    old=[];Z=np.full((g.h+1)*(g.w+1),np.nan)
    for row,v,t,p in decode(s,'terrain'):
        if row['source']!='display':
            old.append((strip(row),v,t,p));continue
        x,y=np.rint((v[:,:2]-g.origin)/g.s).astype(int).T
        Z[y*(g.w+1)+x]=v[:,2]
    typ=np.where(mask,terrain['cat']+10,terrain['cat'])
    new=list(meshes(g,m.astype('u1')*3,typ,Z,s.config['tile_m']))
    for row,v,t,p in new:
        row['source']='display';row['id']='X'+row['id'][1:]
        row['view_color']=bool(row['cat']>=10)
        row['cat']=row['cat']%10
        row['semantic_id']=0 if row['view_color'] else row['cat']
    groupfile(s,'terrain',old+new)
    np.savez(s.work/'tint.npz',class_before=original,tint=mask,visual=terrain['cat'])
    np.savez(s.work/'ground.npz',**terrain)
    test_ground(s);z=np.load(s.work/'floor.npz')['z']
    assert np.allclose(z,before_z,equal_nan=True,rtol=0,atol=.00005)
    print('display inference',mask.sum()/4,'unchanged heights',np.nanmax(abs(z-before_z)))
    print(seams(g,terrain['domain'],decode(s,'terrain')))
if __name__=='__main__':run()
