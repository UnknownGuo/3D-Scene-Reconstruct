from refine import *
def check(site):
    q=np.load(Q/(site+'_rays.npz'))
    v3=Terrain(site,BEFORE/'out');v4=Terrain(site,OUT)
    d=np.load(Q/(site+'.npz'))
    start,tail=q['start'],q['tail'];status=q['reason']
    oldz=v3.z;newz=v4.z
    out=[]
    for j,(a,b) in enumerate(zip(start,tail)):
        u=-np.inf;v=-np.inf;cell=(-1,-1);pos=np.full(3,np.nan)
        for r,c,x,y in spans(a,b,v3.origin,v3.shape):
            for z in [x,y]:
                u=max(u,height(oldz[r,c],r,c,z)-z[2])
                n=height(newz[r,c],r,c,z)-z[2]
                if n>v:v=n;cell=(r,c);pos=z
        out.append((u,v,*cell,*pos))
    raw=np.asarray(out);miss=raw[:,1]>=-1e-5
    ready={}
    for k,idx in {'all':np.ones(len(raw),bool),'asset':q['asset'],'applied_path':status==0,'excluded':status!=0}.items():
        ready[k]=dict(n=int(idx.sum()),v3=int((idx&(raw[:,0]>=-1e-5)).sum()),v4=int((idx&miss).sum()),improved=int((idx&(raw[:,1]<raw[:,0]-.005)).sum()),worsened=int((idx&(raw[:,1]>raw[:,0]+.005)).sum()))
    print(site,ready,flush=True)
    if np.any(miss&q['asset']):
        i=np.flatnonzero(miss&q['asset']);r,c=raw[i,2:4].astype('i').T
        info=np.c_[i,r,c,raw[i,1],status[i],v3.ev[r,c],v3.group[r,c],v4.group[r,c],d['top'][r,c],raw[i,-1]]
        print('miss asset',np.round(info[:10],3),flush=True)
    np.savez_compressed(Q/(site+'_linecheck.npz'),rows=raw,index=q['active'],asset=q['asset'],reason=status)
    dump(Q/(site+'_linecheck.json'),ready)
if __name__=='__main__':
    for s in sys.argv[1:]:check(s)
