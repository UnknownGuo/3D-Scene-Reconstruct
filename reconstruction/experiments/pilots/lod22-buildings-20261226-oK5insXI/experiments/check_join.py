from foundation import *
from meshcraft import *
import structure
for name in ['tower','home','village','hall']:
 os.chdir(ROOT/'runs'/name)
 c,j,A=runtime()
 U=A['U']; P=sh.from_geojson(c['roof'])
 for foldid in ([3] if name=='hall' else [3,0,1,2]):
    R=load('bays.json') if name=='hall' else structure.learn(P,U[A['fold']!=foldid])
    try:
        q,opt,w,qa=assemble(R,c)
        v,f,t=q;z=roofs_at(v[f].astype(float),U);e=z-U[:,2]
        print(name,foldid,len(f),'OOF err',np.quantile(abs(e[A['fold']==foldid])if foldid<3 else abs(e),[.5,.9]),'min area',qa['.wall']['min_area_m2'],'pred',abs(z-structure.predict(R,U)).max() if name!='hall'else None,flush=True)
    except Exception:
        import traceback;traceback.print_exc()
        break
