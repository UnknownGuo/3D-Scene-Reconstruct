"""Stage 1. Reuse measured solids and their IDs. Explicitly close open elevated sheets."""
from pathlib import Path
import os,sys,hashlib,json,time,csv
from collections import defaultdict,Counter
import numpy as np
import shapely as sh
import trimesh as tm
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from exchange import put,read,default
M,P,T,W,L,C,SIX,M44=[Path(os.environ[k]) for k in 'M P T W L A SIX M44'.split()]
SITES=os.environ['SITES'].split()
sys.path.append(str(T/'v2/deps'))
import manifold3d as mf
CORE=(P.parent/'coarse-outdoor-20261225-gEaSY6sO/../candidate/reconstruction/coarse_auto/auto').resolve()
sys.path.append(str(CORE))
import checks
def load(p):return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=1,default=default)+'\n');t.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(str(msg))
def records(p,rows):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',encoding='utf-8-sig',newline='')as h:
        z=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        z.writeheader()
        for r in rows:z.writerow({k:json.dumps(t,ensure_ascii=False,default=default)if isinstance(t,(list,dict,np.ndarray))else t for k,t in r.items()})
def inputs(site):
    folder=P/'inputs'
    m44=folder/(site+'_m44');path=m44 if (m44/'raw.json').is_file()else folder/site
    rec=load(path/'raw.json')
    need(rec['unit']==1.,'metric units')
    inv=load(SIX/site/'inventory.json')if(SIX/site/'inventory.json').exists()else {}
    variants=defaultdict(list);groups=defaultdict(list)
    elevated={}
    for q in rec['objects']:
        d=q['props'];group=d.get('group');uid=d.get('parent_id')
        if group in ('levels','buildings')and 'object_id'in d:
            uid=d['object_id']
            if group=='levels'and not elevated:elevated={x['id']:x for x in load(C/'model/A/levels.json')}
        elif uid not in inv:continue
        if uid not in inv and group not in ('levels','buildings'):continue
        if rec['layers'][0] in q['layers']:groups[uid].append(q)
        elif uid in inv and inv[uid]['category']=='suspect'and(q['props'].get('role')=='alt'or q['props'].get('status')=='candidate'):variants[uid].append(q)
    need(set(groups)=={k for k,x in inv.items()if x['category']!='suspect'} if inv else True,('inventory',site,set(groups)^set(inv)))
    if elevated:
        expected=elevated|{r['id']:r for r in load(C/'model/A/buildings.json')}
        need(set(groups)==set(expected),'elevated IDs')
    for uid,x in inv.items():
        if x['category']=='suspect':need(uid not in groups,'suspect on default')
    return path,rec,groups,variants,inv,elevated
def pull(z,x):
    k=x['key'];v=z[k+'_v'].astype('f8');f=z[k+'_f'].astype('i4')
    need(v.shape==(x['vertices'],3)and f.shape==(x['faces'],3),'raw')
    return v,f
def edges(f):
    ed=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    pairs,i,inv,n=np.unique(np.sort(ed,axis=1),axis=0,return_index=True,return_inverse=True,return_counts=True)
    return ed[i],inv.reshape(-1),n
def normal(v,f):
    tr=v[f]
    return np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0])
def parts(vf):
    off=np.cumsum([0]+[len(q[0])for q in vf])
    return np.vstack([q[0]for q in vf]),np.vstack([q[1]+k for k,q in zip(off,vf)])

def compact(v,f):
    ii,idx=np.unique(f,return_inverse=True)
    return v[ii],idx.reshape(f.shape).astype('i4')
def solid(v,f):
    return mf.Manifold(mf.Mesh64(np.array(v,dtype='f8',order='C',copy=True),np.array(f,dtype='uint64',order='C',copy=True)))
def mesh(m):
    z=m.to_mesh64()
    return compact(np.asarray(z.vert_properties)[:,:3].copy(),np.asarray(z.tri_verts,dtype='i4').copy())
def split(v,f):
    # Components via shared edges (no accidental vertex-only join).
    e,i,n=edges(f);need(np.all(n==2),'closed parts required')
    ji=np.argsort(i).reshape(-1,2)//3
    a=coo_matrix((np.ones(len(e)),ji.T),shape=(len(f),)*2)
    ncomp,c=connected_components(a,directed=False)
    return [compact(v,f[c==j])for j in range(ncomp)]
def close_sheet(v,f,thickness=.08):
    e,i,n=edges(f);ends=e[n==1]
    need(n.max()<=2 and len(ends)>0 and (normal(v,f)[:,2]>1e-6).all(),'single upward sheet')
    pinches=np.flatnonzero(np.bincount(ends.ravel())>2)
    old=len(v);original_xy=.5*normal(v,f)[:,2].sum()
    if len(pinches):
        # Cut a 1 mm chamfer around point-only contacts between diagonal grid cells.
        # The observed plane of each affected triangle stays exactly the same.
        pinch=set(pinches.tolist());book={};new=[];g=[]
        def step(a,b):
            if(a,b)not in book:
                d=v[b]-v[a]
                book[a,b]=old+len(new)
                new.append(v[a]+.001*d/np.linalg.norm(d[:2]))
            return book[a,b]
        for face in f.tolist():
            poly=[]
            for h,j in enumerate(face):
                if j in pinch:poly.extend([step(j,face[h-1]),step(j,face[(h+1)%3])])
                else:poly.append(j)
            g.extend([[poly[0],a,b]for a,b in zip(poly[1:],poly[2:])])
        v,f=compact(np.vstack([v,new]),np.asarray(g))
        e,i,n=edges(f);ends=e[n==1]
        need(n.max()<=2 and np.bincount(ends.ravel()).max()==2,'bevel')
    h=len(v);q,r=ends.T
    sides=np.vstack([np.c_[r,q,q+h],np.c_[r,q+h,r+h]])
    bottom=v.copy();bottom[:,2]-=thickness
    g=np.vstack([f,f[:,::-1]+h,sides]).astype('i4')
    return np.vstack([v,bottom]),g,dict(method='thin closed slab beneath source sheet',assumed_thickness_m=thickness,
           point_contacts=len(pinches),corner_cut_m=.001 if len(pinches)else 0.,old_xy_area=original_xy,
           trimmed_xy_m2=original_xy-.5*normal(v,f)[:,2].sum(),top_faces=len(f),side_faces=len(sides))
def manifold_join(v,f):
    sub=split(v,f)
    if len(sub)==1:return v,f,dict(method='original shell unchanged',n_parts=1)
    joined=mf.Manifold.batch_boolean([solid(a,b)for a,b in sub],mf.OpType.Add)
    need(joined.status()==mf.Error.NoError,'union status')
    p,t=mesh(joined)
    return p,t,dict(method='solid union, coincident interior faces removed',n_parts=len(sub),volume_change_m3=joined.volume()-sum(solid(a,b).volume()for a,b in sub))
def shell(vfs,layer=None):
    v,f=parts(vfs)
    if layer is not None:return close_sheet(v,f)
    e,i,n=edges(f)
    if(n==1).any():
        a,ix=np.unique(v,axis=0,return_inverse=True)
        b=ix.reshape(-1)[f]
        need((edges(b)[2]==2).all(),'nonconforming roof-wall border')
        return a,b,dict(method='exact common vertices between open roof and wall',identical_vertices_joined=len(v)-len(a))
    return manifold_join(v,f)
def near_pairs(a,b,selftest=False):
    # Same exact plane overlap kernel as upstream, avoid a quadratic full pair matrix.
    low=a.min(1);hi=a.max(1);lo=b.min(1);high=b.max(1)
    def boxes(p,q):return sh.box(p[:,0],p[:,1],q[:,0],q[:,1])
    i,j=sh.STRtree(boxes(lo,high)).query(boxes(low,hi))
    mask=(low[i,2]<=high[j,2])&(hi[i,2]>=lo[j,2])
    if selftest:mask&=i<j
    return i[mask],j[mask]
import types
intersect=types.FunctionType(checks.intersect.__code__,{**checks.__dict__,'pairs':near_pairs},argdefs=checks.intersect.__defaults__)
def crossing(v,f):
    t=v[f].astype('f8')
    return len(intersect(t,t,True)[0])
def incidence(f,V):
    # Directed vertex links must form exactly one cycle per used vertex.
    e,i,n=edges(f)
    h=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    miss=np.count_nonzero(n==1);bad=np.count_nonzero(n>2)
    ori=int(np.count_nonzero(np.bincount(i,weights=np.where(h[:,0]<h[:,1],1,-1))))
    if miss or bad or ori:return dict(open_edges=miss,non_manifold_edges=bad,bad_winding=ori,bad_links=-1)
    # Halfedge -> opposite across its undirected edge -> next emanating from the same vertex.
    ordered=np.argsort(i).reshape(-1,2)
    flip=np.empty(len(i),np.int32);flip[ordered]=ordered[:,::-1]
    nxt=3*(flip//3)+(flip+1)%3
    adj=coo_matrix((np.ones(len(nxt),'u1'),(np.arange(len(nxt)),nxt)),shape=(len(nxt),)*2)
    rings=connected_components(adj,directed=False,return_labels=False)
    nV=len(np.unique(f))
    return dict(open_edges=miss,non_manifold_edges=bad,bad_winding=ori,bad_links=int(rings)-nV,unused=V-nV)
def check(v,f,stricter=True):
    area2=np.linalg.norm(normal(v,f),axis=1)
    ix=incidence(f,len(v));m=tm.Trimesh(v,f,process=False)
    area=float(area2.min())/2;d=int(np.count_nonzero(area2<=1e-13))
    report=dict(**ix,degenerate=d,min_area=area,crossings=crossing(v,f)if stricter else None,
             volume_m3=float(m.volume),positive=bool(m.is_volume),duplicate_positions=len(v)-len(np.unique(v,axis=0)))
    if stricter:
        from proofs import selfcheck
        report['exact_self_count'],report['example_pair']=selfcheck(v,f)
    report['ok']=not(any(ix.values())or d or report['crossings']or report.get('exact_self_count',0))and report['positive']
    return report
def main_check():
    allres={}
    for s in SITES:
        path,rec,groups,variants,inv,elev=inputs(s);c=Counter()
        with np.load(path/'raw.npz')as z:
            for k,xx in groups.items():
                try:
                    v,f,method=shell([pull(z,x)for x in xx],elev.get(k))
                    qa=check(v,f);poor=check(v.astype('f4').astype('f8'),f,False)
                    cross=not qa['ok'];fp=not poor['ok']
                    c[(cross,fp,qa['duplicate_positions']>0)]+=1
                    allres[s+'/'+k]=dict(quality=qa,low=poor,method=method)
                    if cross or fp: print('ISSUE',s,k,qa,poor)
                except Exception as x:
                    allres[s+'/'+k]=dict(error=repr(x));print('ERR',s,k,repr(x))
        print('summary',s,len(groups),c)
    save(M/'diagnostic.json',allres)
if __name__=='__main__':main_check()
