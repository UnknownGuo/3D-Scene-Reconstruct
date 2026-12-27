"""Training sources only. All coordinates transformed into the scene frame once."""
from coarse import *
from core import location
from observations import geometry,clouds,batches
def prepare(site,root):
    dest=root/site;dest.mkdir(exist_ok=False,parents=True)
    prev=load(M/'base'/site/'ready.json')
    camera=geometry(site);save(dest/'cameras.json',camera)
    objects={o['id']:np.array(o['bbox'])for o in prev['objects']if o['kind']=='building'}
    if not objects:save(dest/'ready.json',dict(site=site,n=0,training_views=len(camera)));return
    src,digest,tf=clouds(site);need(sha(src)==digest,'training cloud hash')
    buf=defaultdict(list);n=0;offset=location(site)
    for k,X,normal0 in batches(src,tf,offset):
        n+=len(X)
        # One coordinate sort per chunk. Guard bands are uniform and logged.
        ix=np.argsort(X[:,0]);vals=X[ix,0]
        for name,(p,q)in objects.items():
            a,b=np.searchsorted(vals,[p[0]-1.25,q[0]+1.25])
            z=ix[a:b];y=X[z,1];h=X[z,2]
            sel=z[(y>=p[1]-1.25)&(y<=q[1]+1.25)&(h>=p[2]-4.)&(h<=q[2]+8.)]
            if len(sel):
                buf[name].append((sel.astype('i4')+k,X[sel].copy(),normal0[sel].copy()if normal0 is not None else None))
    book={}
    for name in objects:
        data=buf[name];idx=np.concatenate([a[0]for a in data])if data else np.empty(0,'i4')
        X=np.vstack([a[1] for a in data])if data else np.empty((0,3),'f4')
        N=np.vstack([a[2]for a in data])if data and tf is not None else np.empty((0,3),'f4')
        fn=dest/(name+'.npz');np.savez(fn,p=X,normal=N,source_id=idx)
        book[name]=dict(n=len(X),normal=len(N),sha256=sha(fn))
    save(dest/'ready.json',dict(schema='local xyz point samples, measured orientation if available, unobserved normals empty',
        site=site,training_views=len(camera),cameras_sha=sha(dest/'cameras.json'),source=str(src),source_sha=digest,source_n=n,
        matrix=tf,offset=offset,n=len(objects),objects=book,padding_m=dict(xy=1.25,below=4,above=8)))
    print(site,n,len(camera),len(objects),sum(v['n']for v in book.values()))
if __name__=='__main__':
    root=M/sys.argv[1]
    for s in SITES:
        if not (root/s/'ready.json').exists():prepare(s,root)
