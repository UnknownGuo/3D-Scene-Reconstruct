"""Additional 2D arrangement experiments. Locked shell and registered folds.
XY locations are shared by every incident cell. Measured image-line support
is used on full development fits only, never in a leave-out fold.
"""
from foundation import *
from jointfit import checked,heights
from policy import A,O,W,assess,table
from topology_base import save_parts,check_geometry,combine,Scene,bundles,add_hits,tris_of
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
import pitch_graph,block_planes,meshcraft,terrace,pitch_support,registered,views,cv2,traceback
from hypothesis import underside
from rhythm import local,back
from assessment import depth_test
def cut(cost,links):
    # label 0 means keep. Each bidirectional Potts edge is counted once.
    n=len(cost);cap=np.zeros((n+2,n+2),dtype=np.int64);s=n;t=n+1
    cap[s,:n]=np.rint(cost[:,1]*10000);cap[:n,t]=np.rint(cost[:,0]*10000)
    for i,j,w in links:cap[i,j]=cap[j,i]=round(w*10000)
    net=csr_matrix(cap);flow=maximum_flow(net,s,t).flow
    residual=net-flow;residual.eliminate_zeros()
    reachable=set(breadth_first_order(residual,s,directed=True,return_predecessors=False))
    return np.array([int(j not in reachable)for j in range(n)])
def penalty(err):
    a=np.abs(err)
    return np.minimum(a,.8)+.25*np.clip((a-.22)/.16,0,1)
def graph_refit(field,u,z):
    pos=field.labels(u);new=[];links=[];cost=[]
    for j,p in enumerate(field.planes):
        ids=pos==j;A=np.c_[u[ids],np.ones(ids.sum())];e=z[ids]-A@p
        # A second label estimates the center of the supported height interval.
        grid=np.arange(-12,13)*.0125
        score=penalty(e[:,None]-grid).sum(0)+.14*len(e)*abs(grid)
        a=grid[score.argmin()]
        cost.append([penalty(e).sum(),score.min()+.04]);new.append(p+[0.,0.,a])
        for i in range(j):
            l=field.polys[i].intersection(field.polys[j]).length
            if l>.02:links.append((i,j,.014*min(6,l)))
    labels=cut(np.array(cost),links)
    field.planes[labels==1]=np.array(new)[labels==1]
    return dict(switched=int(labels.sum()),pairs=len(links))
def evidence(rows,cam):
    cache=[]
    cam.need_rgb=True
    try:
        for r in [q for q in rows if q['role']=='primary'][:7]:
            view,img=views.read(r)
            edge=cv2.Canny(img,45,105)
            cache.append((view,cv2.distanceTransform(255-edge,cv2.DIST_L2,3)))
    finally:cam.need_rgb=False
    return cache
def edge_support(points,cache):
    if not cache or not len(points):return 0.
    votes=np.zeros(len(points),int)
    for cam,d in cache:
        uv,z=views.project(cam,points);x,y=np.rint(uv).astype(int).T;h,w=d.shape
        hit=(z>1)&(x>=0)&(x<w)&(y>=0)&(y<h)
        i=np.flatnonzero(hit)
        near=abs(cam['z'][y[i],x[i]]-z[i])<.40
        votes[i]+=near&(d[y[i],x[i]]<1.5)
    return float(np.sum(votes>=2))
def optimize(field,X,cache):
    u=local(field.T,X);z=X[:,2];M=np.c_[u,np.ones(len(u))];rec=[]
    for axis in [0,1]:
        r=field.rects
        knots=np.unique(r[:,[axis,axis+2]])
        for j0,x0 in enumerate(knots[1:-1],1):
            step=min(.21,(x0-knots[j0-1])*.24,(knots[j0+1]-x0)*.24)
            if step<.02:continue
            mask=(r[:,[axis,axis+2]]==x0)
            near=np.flatnonzero(abs(u[:,axis]-x0)<=step+.001)
            if not len(near):continue
            base=field.labels(u);best=None
            for x in x0+step*np.array([0.,-.4,.4,-1.,1.]):
                for l,b in enumerate([axis,axis+2]):r[mask[:,l],b]=x
                labels=field.labels(u[near])
                hist=np.bincount(base,minlength=len(r))-np.bincount(base[near],minlength=len(r))+np.bincount(labels,minlength=len(r))
                if min(hist)<8:continue
                err=(M[near]*field.planes[labels]).sum(1)-z[near]
                score=penalty(err).sum()+1.2*abs(x-x0)
                hits=0.
                if cache:
                    b=1-axis
                    pts=[]
                    for ix in np.flatnonzero(mask.any(1)):
                        v=r[ix];l=max(.0,v[b]);h=min(field.T['extent'][b],v[b+2])
                        if h-l<.4:continue
                        xy=np.full((18,2),x);xy[:,b]=np.linspace(l,h,18)
                        pts.extend(np.c_[back(field.T,xy),np.c_[xy,np.ones(18)]@field.planes[ix]])
                    hits=edge_support(np.array(pts),cache);score-=.035*hits
                if best is None or score<best[0]:best=score,x,hits
            val=x0 if best is None else best[1]
            for l,b in enumerate([axis,axis+2]):r[mask[:,l],b]=val
            rec.append([axis,x0,val,best[2] if best else 0.])
    return rec
def build(c,inv,X,template,method,mode,cache):
    P=sh.orient_polygons(sh.from_geojson(c['roof']));w=sh.orient_polygons(sh.from_geojson(c['wall']))
    fixed=template['support']=='original'
    if fixed:
        walls,w=meshcraft.wall_parts(dict(c,movable_intermediate=True),c['z0']+.5)
        Q=meshcraft.snap_roof(P,w)
    else:Q,_=terrace.outline(c,inv);w=Q
    v=template['shape'];field=block_planes.PlaneTree.__new__(block_planes.PlaneTree)
    field.T=v['T'];field.rects=np.array(v['bounds'],float);field.planes=np.array(v['planes'],float);field.r={}
    record=dict(source='inferred',image_views=len(cache))
    record['locations']=optimize(field,X,cache)
    net=sh.node(sh.MultiLineString([sh.box(*rect).exterior for rect in field.rects]))
    cells=sh.get_parts(sh.polygonize(sh.get_parts(net)));j=field.labels(sh.get_coordinates(sh.point_on_surface(cells)))
    need(len(np.unique(j))==len(cells)==len(field.rects),'lost patch')
    field.polys=cells[j.argsort()]
    uv=local(field.T,X);label=field.labels(uv)
    field.cells=[dict(q=np.flatnonzero(label==j))for j in range(len(cells))]
    if mode!='xy':record['graph']=graph_refit(field,uv,X[:,2])
    shoulder=pitch_support.constrained(c,Q,field,X) if method=='tree_slope' else None
    roof,base,info=pitch_graph.model(Q,field,w,shoulder=shoulder)
    if fixed:wall=meshcraft.wall_parts(dict(c,movable_intermediate=True),base)[0]['.wall']
    else:wall=underside(w,base,c['base'],merge_nearby=.0001)[0]
    items=dict(wall=(wall[0],wall[1],np.full(len(wall[1]),900,'i')),roof=roof)
    updated,fit=checked(items,X)
    return updated,dict(record,fit=fit)
def run(site):
    os.chdir(ROOT/'batch'/site);cam=registered.Cameras();inv=load('inventory.json')
    scene=Scene(bundles('.'),0);results=[]
    for r in load(A/'rows.json'):
        if r['site']!=site or r['method'] not in ('tree','tree_slope') or r['trial_status']!='measured':continue
        k=r['id'];c=inv[k];rows=cam.rows(c);p=W/r['evidence']
        data=np.load(p/'oof.npz');U,F=data['U'],data['fold'];full=load(p/'result.json')
        masks=evidence(rows,cam)
        for mode in ['xy','labels','lines']:
            out=O/'arrange'/site/k/mode;out.mkdir(exist_ok=True,parents=True)
            rec=dict(site=site,id=k,mode=mode,status='failed',log=[])
            try:
                z=np.full(len(U),np.nan)
                for i in ([-1] if mode=='lines'else [0,1,2,-1]):
                    X=U[F!=i];label='full'if i<0 else 'fold%d'%i
                    need(hashlib.sha256(np.ascontiguousarray(X).view('u1')).hexdigest()==full['passes'][i]['train_digest'],'training mask mismatch')
                    mesh,log=build(c,inv,X,load(p/(label+'_model.json')),r['method'],mode,masks if mode=='lines' else [])
                    rec['log'].append(log)
                    mesh=save_parts(out/label,mesh)
                    if i>=0:z[F==i]=heights(mesh,U[F==i])
                if mode!='lines':
                    need(np.isfinite(z).all(),'uncovered grid')
                    g=assess(r,p,U,F,z)
                    rec.update(metrics=stats(z-U[:,2]),whole=not set(g['regions']['failed'])&{'all','original'},
                        any_failure=any(q['failed'] or q['pending']for q in g.values()))
                    save(out/'regions.json',g);np.savez_compressed(out/'oof.npz',pred=z,U=U,fold=F)
                d=rg_score=registered.sample_views(c,{'trial':combine(mesh)},rows,out)
                dep=depth_test(d,'trial',load(Path('objects')/k/'display_check.json')['summary'])
                rec.update(status='measured',depth=dep,regular=all(q['fit']['regular']for q in rec['log']),
                      contacts=add_hits(scene.contacts(k,scene.bodies[k]),scene.contacts(k,tris_of(mesh))))
            except Exception as e:rec.update(error=str(e)[:200]);traceback.print_exc()
            save(out/'trial.json',rec);results.append(rec);print(k,mode,rec['status'],rec.get('whole'),flush=True)
    save(O/'arrange'/(site+'.json'),results)
if __name__=='__main__':run(sys.argv[1])
