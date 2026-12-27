from localroof import *
from audit import clip_pairs
from join_policy import self_count,tri
for site,ks in [('plymouth',['B095','B090','B097','B093','B098','B100','B147','B067']),('village_farm',['B082','B069','B083','B084','B053','B033','B036']),('industrial',['B047'])]:
 os.chdir(ROOT/'batch'/site)
 for k in ks:
    p=Path('objects')/k;A=np.load(p/'samples.npz');X=A['U'];c=load(p/'case.json');c['movable_intermediate']=True;P=sh.from_geojson(c['roof'])
    out=[]
    for i in [-1,0,1,2]:
        a=A['fold']!=i;U=X[a];V=X if i<0 else X[~a]
        base=load(p/('fit.json' if i<0 else f'fit_fold{i}.json'));r,note=select(P,U,base);F=Function(r,U)
        try:
            roof,walls,qa,ev=assemble(c,P,F)
            t=tri(roof);z=roofs_at(t,V)
            err=abs(z-V[:,2])
            out.append((r['kind'],int(ev['knots']),np.round(np.percentile(err,[50,90]),3).tolist(),ev['distant']))
            if i<0:
                 shell=np.vstack([t,tri(walls['.wall'])]);own=self_count(shell)
                 if own:print(k,'self',own)
        except Exception as e:
            print(k,i,type(e),str(e)[:110],flush=True);break
    print(k,out,flush=True)
