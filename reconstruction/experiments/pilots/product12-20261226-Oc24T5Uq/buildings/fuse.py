"""Eliminate numerical separation inside a single building. Never glue different asset IDs."""
from overlap import *
from seat import closure,reseat
from proofs import near
from short import simplify_valid
def interfaces(q):
    sub=split(q['v'],q['f']);edges0=[];hits=defaultdict(set);close=[]
    for i,(v,f)in enumerate(sub):
        N=normal(v,f);up=N[:,2]>.12*np.linalg.norm(N,axis=1)
        vert=np.unique(f[up]);X=v[vert]
        for j,(w,g)in enumerate(sub):
            if i==j:continue
            U=normal(w,g);down=U[:,2]<-.12*np.linalg.norm(U,axis=1)
            ii,old,d=near(w,g[down],X)
            height=old[:,2]-X[:,2]
            ok=(d<=.00040)&(height>0.)&(height<=.00040)
            if ok.sum()<3:continue
            # A nonzero contact patch, not a vertex coincidence.
            hull=sh.convex_hull(sh.multipoints(X[ok,:2]))
            if hull.area<.001:continue
            edges0.append((i,j))
            hits[i].update(vert[ok].tolist())
            close.append(dict(lower=i,upper=j,lower_vertices=int(ok.sum()),hull_area=hull.area,min_d=d[ok].min(),max_d=d[ok].max(),
                 delta_z=height[ok].max()))
    if not edges0:return sub,hits,close,len(sub)
    gr=coo_matrix((np.ones(len(edges0)),np.array(edges0).T),shape=(len(sub),len(sub)))
    components=connected_components(gr,directed=False,return_labels=False)
    return sub,hits,close,components
def direct(sub,hits,close):
    copies=[(v.copy(),f)for v,f in sub]
    for p in close:
        i,j=p['lower'],p['upper'];v,f=copies[i];w,g=sub[j];ix=np.array(sorted(hits[i]))
        dist,idx=cKDTree(w).query(v[ix])
        mask=(dist<.00042)&(np.linalg.norm(v[ix,:2]-w[idx,:2],axis=1)<.00002)&(w[idx,2]>v[ix,2])
        v[ix[mask]]=w[idx[mask]]
    v,f=parts(copies);xx,z=np.unique(v,axis=0,return_inverse=True)
    ff=z.ravel()[f]
    a,inv,c=np.unique(np.sort(ff,axis=1),axis=0,return_inverse=True,return_counts=True)
    need(np.max(c)==2,'no full matched face')
    ff=ff[c[inv.ravel()]==1]
    v,f=compact(xx,ff);need(np.all(edges(f)[2]==2),'partial perimeter')
    return v,f
def joined(q,t):
    sub,hits,close,expected=interfaces(q)
    if expected==len(sub):return q
    original=solid(q['v'],q['f']);actions=[]
    for gap,tolerance in [(0.,0.),(.00035,.00008),(.00055,.00018),(.00075,.00038),(.00095,.00048)]:
        try:
            if gap==0:v,f=direct(sub,hits,close)
            else:
                cells=[]
                for j,(u,g)in enumerate(sub):
                    w=u.copy()
                    if j in hits:
                        # Extend only the facing upper wall and post vertices through the tiny measured gap.
                        ii=np.array(sorted(hits[j]))
                        w[ii,2]+=gap
                    cells.append(solid(w,g))
                joined=mf.Manifold.batch_boolean(cells,mf.OpType.Add).simplify(tolerance)
                need(joined.status()==mf.Error.NoError,'boolean union')
                v,f=mesh(joined)
            v,f,clean,quality,single=simplify_valid(v,f)
            need(len(split(v,f))==expected,'component count')
            ids,names,num=regular_groups(v,f)
            delta=float(solid(v,f).volume()-original.volume())
            meta=dict(q['meta'],quality=quality,quality_float32=single,group_names=names,group_counts=num)
            meta['weld']=dict(before=len(sub),after=expected,contacts=close,method='duplicate faces removed'if not gap else 'wall tops locally prolonged into adjoining solid then exact contact checked',
                extension_m=gap,simplification_m=tolerance,delta_volume_m3=delta,cleanup=clean,failures=actions)
            out=dict(q,v=v,f=f,meta=meta,groups=ids,evidence='inferred',mat='concrete')
            out,qa=reseat(out,t)
            need(len(split(out['v'],out['f']))==expected,'new ground split')
            return out
        except (ValueError,RuntimeError)as e:
            actions.append(dict(extension=gap,simplification=tolerance,error=str(e)[:900]))
    raise ValueError(str(actions))
def examine(src,dest,s,kind):
    obj=inventory(s,src);t=Terrain(s);rows=[]
    for k,q in obj.items():
        if q['kind']!='building' or len(split(q['v'],q['f']))<=1:continue
        try:
            out=joined(q,t)
            w=out['meta'].get('weld')
            if w:
                emit(dest/kind,out);print(s,kind,k,w['before'],'->',w['after'],w['extension_m'],round(w['delta_volume_m3'],5))
            else:print('distinct',s,kind,k)
            rows.append(dict(id=k,qa=w))
        except Exception as issue:
            print('failure',s,kind,k,str(issue)[-215:])
            rows.append(dict(id=k,error=str(issue)))
    save(dest/'logs'/s/(kind+'.json'),rows)
if __name__=='__main__':
    root=M/sys.argv[1]
    for s in sys.argv[2:]or SITES:
        examine(BASE,root,s,'base');examine(M/'lod22',root,s,'lod22')
