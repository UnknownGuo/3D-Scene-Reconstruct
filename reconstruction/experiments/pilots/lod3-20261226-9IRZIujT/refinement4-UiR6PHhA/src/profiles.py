from probes4 import *
from pixelcheck import model
for k in sys.argv[1:]:
    site,b=k.split('/')
    q=DATA/k;r=Roof(q)
    cat=load(ROOT/'batch'/site/'inventory.json')[b]
    v,f,m,*_=model(ROOT/'batch'/site,cat,preview=True)
    T=v[f];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);horizontal=abs(n[:,2])>.99*length(n)
    print(k,'roof',r.zz,Counter(m),[(str(i), np.unique(np.round(T[(m==i)&horizontal,:,2],2))[:10]) for i in set(m)])
    for group in series(tracks(q)):
        xy=np.stack([t['xy']for t in group]);u=canonical(unit(np.mean([t['u']for t in group],0)));v=left(u)
        Z=np.median([t['z'] for t in group])
        print(' group',np.round([*u,Z],2),len(group),'w',round(np.median([t['w']for t in group]),2))
        obs=sorted([(round(float(t['xy']@u),2),round(float(t['xy']@v),2),t['n']) for t in group],key=lambda p:p[1])
        print(' coords',obs)
        y,x=np.where(r.mask);p=np.c_[x,y]*r.s
        s=cKDTree(xy).query(p)[0]<2.5;vals=r.d['depth'][y[s],x[s]]-Z
        valid=vals[(vals>-4)&(vals<1.)]
        print(' md',sorted(Counter(np.round(valid*10).astype(int)).items(),key=lambda x:-x[1])[:8])
        for f in np.arange(-2.25,2.5,.5):
            mid=xy+v*f
            I=r.at(mid[:,None,:]+u[None,:]*np.linspace(-.58,.58,11)[None,:,None])
            z=r.d['depth'][I]-Z;a=z[(z>-4)&(z<2.)]
            print(round(f,2),np.round([np.median(r.Z[I])-Z]+list(np.percentile(a,[15,50,85])if len(a)else [-9]*3)+[len(a)/z.size],2),end='  ')
        print()
