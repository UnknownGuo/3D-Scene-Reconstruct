from heat4 import *
def check(k):
 q=DATA/k;r=Roof(q);h=base(k);c=answers(q);pri=load(R/(q.parent.name+'_priors.json'));g=Surface(h)
 for t in single_candidates(r,c,pri,[]):
    C=r.xyz(t['xy'],t['z']);U=worlddir(r,t['u']);V=worlddir(r,t['v']);w=t['w'];L=np.clip(w*.84,.88,1.56)
    print(k,t['name'],np.round([w,L,*V[:2],C[2]-g(C)],3))
    grid=np.array([[C+V*f+U*s*w for s in (-.5,-.4,0,.4,.5)]for f in [-.2,0,L*.2,L*.5,L*.75,L]])
    print(np.round(g.sample(grid.reshape(-1,3))[0].reshape(-1,5)-C[2],2))
    try:
     a=Mounted('solar_thermal',{});T=C.copy();heater(a,T,U,V,w,L,g,17)
     dangers={}
     for p in a.parts:
        if p['name'] in ('foot','stand'):continue
        v=vertices(p);z,_=g.sample(v);dz=np.nanmin(v[:,2]-z)
        if dz<-.003:dangers[p['name']]=min(round(dz,4),dangers.get(p['name'],2))
     print('delta',round(T[2]-C[2],3),'gaps',dangers)
    except ValueError as e:print(e)
for k in sys.argv[1:]:check(k)
