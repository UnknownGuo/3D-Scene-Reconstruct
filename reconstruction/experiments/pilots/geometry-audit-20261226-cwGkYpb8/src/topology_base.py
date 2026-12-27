"""Parent of every topology action is the isolated, hash-checked first checkpoint."""
from foundation import *
from assessment import table,depth_test,CUTS,ROLES
from cohort import units,aggregate
from audit import bundles,part,clip_pairs
from join_policy import tri,Scene,self_count,add_hits
from meshcraft import solid
from collections import Counter,defaultdict
import surface_review as sr
W=Path(os.environ['W']);P2=Path(os.environ.get('SECOND',W/'products/phase2'));IN=P2/'inputs'
META=W/'meta/stage2';A1=IN/'assessment'
def control(site):
    return {q['id']:q for q in load(A1/'rows.json')if q['site']==site}
def native_trial(site,k):
    # Reload only the triangles that Blender actually wrote. The original 01
    # branch uses verified detached copies of geometrically identical surfaces.
    dest=IN/'scenes'/site
    data={}
    with np.load(dest/'native.npz')as raw:
        for u in load(dest/'layout.json')['created']:
            if not u.startswith(k+'.test.'):continue
            data[u.split('.')[-1]]=tuple(raw[u+'_'+n] for n in ('v','f','id'))
    need({'wall','roof'}<=set(data),'native candidate')
    return data
def scene11(site,db):
    scene=Scene(db,0);r=control(site);sets={}
    for k,row in r.items():
        if row['inspect11']:
            sets[k]=native_trial(site,k)
            scene.put(k,tris_of(sets[k]))
        else:
            sets[k]={}
            for item in ['roof','wall']:
                u=k+'.'+item;v,f=part(db,u)
                sets[k][item]=(v,f,db[1].get(u+'_segment',np.full(len(f),900 if item=='wall'else 10,'i')))
            extras=[u for u in db[2][0]if db[0][u]['cls']=='building'and db[0][u]['parent_id']==k and u not in [k+'.wall',k+'.roof']]
            need(not extras,('unexpected base',k,extras))
    return r,sets,scene
def tris_of(items):return np.vstack([tri(q)for q in items.values()])
def combine(items):
    import registered
    return registered.fuse([q[:2]for q in items.values()])
def save_parts(out,items):
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'geometry.npz',**{k+'_'+n:np.asarray(z,'i'if n!='v'else 'f')for k,q in items.items() for n,z in zip(('v','f','tag'),q)})
    return read_parts(out)
def read_parts(out):
    with np.load(out/'geometry.npz')as a:
        return {name[:-2]:tuple(a[name[:-2]+'_'+k] for k in ('v','f','tag'))for name in a if name.endswith('_v')}
def check_geometry(items):
    s=solid(items['wall'],items['roof'])
    tests={k:sr.evaluate(*q)for k,q in items.items() if k=='roof' or k.startswith('unit')}
    t=tris_of(items)
    need(np.isfinite(t).all()and not self_count(t),'self intersection')
    for k,q in items.items():
        if k.startswith('post'):
            from geomcheck import verify
            import trimesh
            m=trimesh.Trimesh(*q[:2],process=False)
            need(verify(*q[:2])['open_edges']==0 and m.is_volume,'column')
    return dict(closed=s['closed'],volume=s['volume_m3'],surfaces=tests,regular=all(v['passed']for v in tests.values()),self_count=0)
def compare_to(g,base,high=False):
    issues=[];deltas={}
    for role in ROLES:
        row=g.get(role)
        if not row or not row['n']:
            issues.append(role+'_missing');continue
        for key in ['frozen','main','review11']+(['old10'] if high else []):
            other=base[role][key]
            need(other and other['n']==row['n']==row['hits']+row['missing'],'rays changed')
            for h in CUTS:
                v='within'+str(h);delta=row[v]-other[v];lab=role+'_'+key+'_'+str(h)
                deltas[lab]=delta
                if delta<0:issues.append(lab)
    return dict(passed=not issues,delta_counts=deltas,failed=issues)
def selected_inputs(site,k):
    return load(A1/site/k/'cameras.json')
def cameras(c,base,proposals,cams,rows,out):
    import registered
    site,k=c['site'],c['target']
    ctrl=selected_inputs(site,k);old=load(ROOT/'batch'/site/'objects'/k/'display_check.json')
    summary=registered.sample_views(c,{'view11':combine(base),**{n:combine(sets)for n,sets in proposals.items()}},rows,out)
    need({(v['role'],v['name']):v['n']for v in load(out/'views.json')['frames']}=={(v['role'],v['name']):v['n']for v in old['frames']},'frame choice or denominator')
    for role in ROLES:
        if not summary[role]:continue
        for field in ('n','hits','missing','within30','within50','within80'):
            need(summary[role]['view11'][field]==ctrl[role]['review11'][field],('parent view mismatch',k,role,field,summary[role]['view11'][field],ctrl[role]['review11'][field]))
    return {n:{role:summary[role].get(n) for role in ROLES}for n in proposals}
def validate_checkpoint(site):
    pin=load(META/'pinned.json')
    need(pin['policy']==digest(META/'policy.json'),'protocol changed')
    for name,val in pin['files'].items():
        if site in name or name=='assessment/rows.json':need(digest(IN/name)==val,('parent changed',name))
    return pin['snapshot']
