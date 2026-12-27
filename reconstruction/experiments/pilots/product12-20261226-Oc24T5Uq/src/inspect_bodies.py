"""Audit exported building triangles directly, once as decoded float32 and once by face groups.
The parent build performs its own double-precision checks. Multiple components are shown even
if all of them are closed; an intentional physical separation needs source justification.
"""
from core import *
from rtmodel import FACETS,readmesh,digest,stats_of_area
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import ctypes as ct
from collections import Counter
import argparse
def cgal():
    library=P/'buildings/spatial.so'
    k=ct.CDLL(str(library)).selfcheck
    k.restype=ct.c_int;k.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    return k
def measure(v,f,g,role_names,threshold=.001):
    part=g['group'];order=np.argsort(part);idx=part[order];keys,start,freq=np.unique(idx,return_index=True,return_counts=True)
    ar=stats_of_area(v,f)
    n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    z=n[:,2]/(ar*2)
    k=g['role']
    roof=np.isin(k,[role_names.index(x) for x in ['roof','skylight','arch','parapet','tower','dormer']])
    wall=np.isin(k,[role_names.index(x) for x in ['wall','step','pillar']])
    tilted=roof&(z>.2)&(z<.99995)
    missing=(~(roof|wall))&(z>.12)
    ed=np.stack((f,np.roll(f,-1,axis=1)),axis=-1).reshape(-1,2).astype('i8')
    w=ed[:,0]*len(v)+ed[:,1];order_key=np.argsort(w);keys_sorted=w[order_key]
    if len(np.unique(w))!=len(w)or not np.array_equal(keys_sorted,np.sort(ed[:,1]*len(v)+ed[:,0])):raise ValueError('unpaired oriented edge')
    opp=order_key[np.searchsorted(keys_sorted,ed[:,1]*len(v)+ed[:,0])]
    eave=roof.repeat(3)&wall[opp//3]
    length=np.linalg.norm(v[ed[eave,0]]-v[ed[eave,1]],axis=1)
    # Each incident half-edge contributes exactly once to a cycle around its vertex.
    nxt=opp//3*3+(opp%3+1)%3
    if not np.array_equal(ed[nxt,0],ed[:,0]):raise ValueError('broken vertex cycle')
    edges=np.arange(len(w))
    loops,lab=connected_components(csr_matrix((np.ones(len(w),'u1'),(edges,nxt)),shape=(len(w),len(w))),directed=False)
    if loops!=len(v)or len(np.unique(ed[:,0]))!=len(v):raise ValueError('nonmanifold or unused vertex')
    n_component,col=connected_components(csr_matrix((np.ones(len(w),'u1'),(ed[:,0],ed[:,1])),shape=(len(v),len(v))),directed=False)
    bounds=[]
    v0=v-v.mean(0)
    volumes=np.bincount(col[f[:,0]],weights=np.einsum('ij,ij->i',v0[f[:,0]],np.cross(v0[f[:,1]],v0[f[:,2]]))/6.)
    for i in range(n_component):
        u=v[col==i];bounds.append([u.min(axis=0),u.max(axis=0)])
    props={}
    for t,mask in [('roof',roof),('wall',wall)]:
        err=0.;count=0;un=0;one=[];bad=[];worst=None
        for key,j,s in zip(keys,start,freq):
            sel=order[j:j+s]
            if not mask[sel[0]]:
                if mask[sel].any():raise ValueError('group spans different roles')
                continue
            if not mask[sel].all():raise ValueError('mixed role')
            count+=1
            if s==1:one.append(float(ar[sel[0]]));continue
            x=v[np.unique(f[sel])];x=x-x.mean(0)
            normal=np.linalg.svd(x,full_matrices=False)[2][-1]
            d=np.max(abs(x@normal))
            if d>err:err=float(d);worst=int(key)
            if d>threshold:bad.append(int(key))
            un+=len(x)
        props[t]=dict(n=count,total_m2=float(ar[mask].sum()),single_n=len(one),single_m2=sum(one),test_vertices=un,peak_m=err,worst_group=worst,over_1mm=bad)
    return dict(components=n_component,bounds=bounds if n_component>1 else [],volume_m3=volumes,loops=loops,edges=len(w)//2,open=0,nonmanifold=0,edge_directions_ok=True,
        eave_edges=int(eave.sum()),eave_m=float(length.sum()),sloped_m2=float(ar[tilted].sum()),upward_not_as_roof_m2=float(ar[missing].sum()),patches=props)
def inspect(root,site,fn):
    d=root/site/'rt'
    md=load(d/'manifest.json');labels=np.memmap(d/'faces.bin',mode='r',dtype=FACETS)
    req(md['export_scope']=='scene'and md['mode']=='welded'and md['site']==site and sha(d/'faces.bin')==md['face_hash'],'scope')
    result=dict(site=site,stage=md['stage'],manifest=sha(d/'manifest.json'),items=[])
    for r in md['objects']:
        if r['kind']not in ('building','other'):continue
        v,f=readmesh(d/r['mesh'])
        req((digest(v),digest(f))==(r['xyz_sha256'],r['tri_sha256']),'mesh changed')
        a=labels[r['face_start']:r['face_start']+len(f)]
        req(digest(a)==r['face_labels_sha256'],'stale patches')
        x=np.ascontiguousarray(v,'f8');pair=np.full(2,-1,np.int32)
        count=fn(len(x),len(f),x.ctypes.data,f.ctypes.data,pair.ctypes.data)
        q=measure(x,f,a,md['roles'])
        q.update(id=r['id'],type=r['kind'],replacement=r['id']in md['building_updates'],self_crossings=count,example=pair if count else None)
        q['watertight']=bool(count==0 and np.all(q['volume_m3']>0))
        result['items'].append(q)
    b=[x for x in result['items']if x['type']=='building']
    z=[x for x in b if x['replacement']]
    summary={}
    for label,subset in [('all',b),('changed',z),('auxiliary',[x for x in result['items']if x['type']=='other'])]:
        summary[label]=dict(n=len(subset),topology=[a['id']for a in subset if not a['watertight']],
        components={a['id']:a['components']for a in subset if a['components']>1},without_eave=[a['id']for a in subset if not a['eave_edges']],
        unmarked_upward_m2=sum(a['upward_not_as_roof_m2']for a in subset),**{k:dict(peak_m=max([a['patches'][k]['peak_m']for a in subset]or[0]),violations=[a['id']for a in subset if a['patches'][k]['over_1mm']],
        groups=sum(a['patches'][k]['n']for a in subset),single_area_m2=sum(a['patches'][k]['single_m2']for a in subset),area_m2=sum(a['patches'][k]['total_m2']for a in subset))for k in ['roof','wall']})
    result['summary']=summary
    print(site,md['stage'],[(label,r['n'],len(r['topology']),len(r['components']),len(r['roof']['violations']),len(r['wall']['violations']),len(r['without_eave']))for label,r in summary.items()],flush=True)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('out',type=Path);ar=ap.parse_args()
    fn=cgal();bad=[]
    for s in sites:
        if not (ar.root/s/'rt').is_dir():continue   # a partial release root carries only assembled scenes
        r=inspect(ar.root,s,fn);save(ar.out/(s+'.json'),r)
        u=r['summary']
        if any(u[k]['topology']for k in ('all','auxiliary'))or u['changed']['roof']['violations']or u['changed']['wall']['violations']:bad.append(s)
    if bad:raise SystemExit('violations in '+str(bad))
