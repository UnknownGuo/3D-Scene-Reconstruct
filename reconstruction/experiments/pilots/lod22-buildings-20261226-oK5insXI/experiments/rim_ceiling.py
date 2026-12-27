from meshcraft import *
from rhythm import local
for k in ('B045','B046'):
 d=Path('objects')/k;a=np.load(d/'oof.npz');U,z=a['U'],a['z'];f=a['fold'];c=load(d/'case.json');P=sh.from_geojson(c['roof'])
 for i in range(3):
    r=load(d/('fit_fold%d.json'%i));u,v=local(r['T'],U).T;w,h=r['extent'];Z=U[:,2]
    R=np.stack([u,w-u,v,h-v]);where=R.argmin(0);ds=R.min(0);bad=abs(z-Z)>.30
    test=f==i
    print(k,i,'all old',sum(test&bad))
    for b in ['median','sided','rise','roof']:
        H=z.copy()
        for j in range(4):
            m=(where==j)&(ds<1.56)
            if b=='median':H[m]=np.interp(ds[m],r['sides'][j]['x'],r['sides'][j]['z'])
            if b=='sided':
                for l in range(4):
                    sq=(v if j<2 else u);part=m&(sq>=l*(h if j<2 else w)/4)&(sq<(l+1)*(h if j<2 else w)/4)
                    if not part[~test].any():continue
                    H[part]=np.interp(ds[part],np.arange(24)*.08,bays.smooth(bays.binmed(ds[part&~test]/.08,Z[part&~test],24),1.))
            if b in ['rise','roof']:
                tmp=r['sides'][j];yy=np.array(tmp['z']);xx=np.array(tmp['x'])
                peak=yy[:10].argmax();base=tmp['median_inner'];top=yy[peak]
                hi=xx[peak:][yy[peak:]<top-.2*(top-base)][0];lo=xx[peak:][yy[peak:]<top-.83*(top-base)][0]
                H[m]=np.interp(ds[m],[hi-.15,lo],[top,base])
                if b=='roof':
                    H[m&(ds>lo)]=bays.addtrend(r,u[m&(ds>lo)],v[m&(ds>lo)])
        e=abs(H-Z)[test];print(b,int((e>.3).sum()),round(np.percentile(e,90),3),'excess',int((e>.30).sum()-.1*len(e)))
