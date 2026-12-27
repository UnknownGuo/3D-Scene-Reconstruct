from continuous import *
import profiles as pr
def interpolate(X,P,R,reg=.38):
    q=envelope(P,X,R);step=q['step'];m,n=q['shape'];shape=(n,m);z=q['z'].reshape(shape)
    v=(X[:,:2]@q['R']-q['lo'])/step;err=X[:,2]-pr.height(q,X)
    def weight(x,w,sc):
        return gaussian_filter(splat(v,w*x,shape),sc/step)
    for sigma in [.42,.60]:
        ww=np.ones(len(X))
        for rep in range(2):
            den=weight(np.ones(len(X)),ww,sigma);corr=weight(err,ww,sigma)/np.maximum(.01,den)
            a=pr.height(dict(q,z=corr.ravel()),X)
            ww=1./np.sqrt(1.+((a-err)/.23)**2)
        for fix in ['wide','supported']:
            # Adapt the continuous envelope only where adjacent training bins show a
            # coherent signed residual. Keep geometric priors on sharply curved areas.
            raw=z+corr*(.85 if fix=='wide' else np.clip(abs(corr)*2.-.10,.10,.95))
            field=project(raw,np.clip(den,.16,1.1),step*.885,180)
            yield (sigma,fix),dict(q,z=field.ravel())
for k in ['B046','B045']:
 d=Path('objects')/k
 c=load(d/'case.json');P=sh.from_geojson(c['roof'])
 U,N=pr.sample(k);F=pr.fold(U)
 for i in range(3):
    r=load(d/('fit_fold%d.json'%i));r['T']['lo']=np.array(r['T']['lo'])
    for param,q in interpolate(U[F!=i],P,r):
        _,a=pr.evaluate(k,fold0=i,solver=lambda *x:q)
        print(k,i,param,np.round(a['test_all'],4),round(a['slopes']['grade'][3],4),a['reject'],flush=True)
