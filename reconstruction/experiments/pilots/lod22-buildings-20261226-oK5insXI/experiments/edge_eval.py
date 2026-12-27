from meshcraft import *
from collections import Counter
from rhythm import local
for k in ('B045','B046'):
 d=Path('objects')/k
 a=np.load(d/'oof.npz');U,z=a['U'],a['z'];f=a['fold'];c=load(d/'case.json');P=sh.from_geojson(c['roof'])
 for ii in list(range(3))+[-1]:
    r=load(d/('fit.json'if ii==-1 else 'fit_fold%d.json'%ii));u,v=local(r['T'],U).T;w,h=r['extent']
    R=np.stack([u,w-u,v,h-v]);where=R.argmin(0);ds=R.min(0);err=(z-U[:,2]);bad=abs(err)>.30
    eg=(f==ii)if ii>=0 else f>=0
    print(k,ii,'N',sum(eg),'excess',int(sum(bad&eg)-.1*sum(eg)),'bad edge 1/1.8/other',sum(bad&eg&(ds<1)),sum(bad&eg&(ds<1.8)),sum(bad&eg&(ds>=1.8)),'caps',len(r['parts']),'opt',len(r['optional']),'xy',np.round(r['columns'],1).ravel()if ii==-1 else '')
    if ii!=-1:continue
    for i in range(4):
        ok=where==i
        print('side',i,'fail 0-2m',sum(ok&(ds<2)&bad))
        def sl(a):
            x=U[ok&(ds>=a)&(ds<a+.2),2]
            return tuple(np.percentile(x,[25,50,75]).round(2).tolist()) if len(x)else None
        print([sl(a)for a in np.arange(.2,1.95,.2)])
    print('troughs',np.round(r['troughs'],2))
    for p in r['parts']+r['optional']:
        if p['col']==0 or p['support']<.58: print(p['kind'],p['row'],p['col'],np.round(p['y'],2),round(p['support'],2))
