"""Remove overlapping portions of coarse solids while preserving every object and previously exposed wall."""
from overlap import *
def verify(q):
    q1=check(q['v'],q['f']);q2=check(f32(q['v']),q['f'])
    need(q1['ok'] and q2['ok'] and q1['duplicate_positions']==0 and q2['duplicate_positions']==0,('invalid trim',q1,q2))
    q['meta'].update(quality=q1,quality_float32=q2)
def clipping(a,mates,t):
    # Clip only a narrow offset of the actual positive-volume contact in plan.
    A=solid(a['v'],a['f']);z0,z1=bbox(a)[:,2]
    intersects=[];clippers=[];actual=0.
    for b in mates:
        B=solid(b['v'],b['f']);I=A^B
        item=pair(a,b);intersects.append(item);actual+=item['volume_m3']
        if not item['positive']:continue
        if a['kind']=='other':
            C=I.project()
            if C.area()<=0:C=B.project()
        else:C=B.project()
        clippers.append(C)
    if not clippers:return a
    log=[]
    for pad,tol in ((.00025,.00008),(.00055,.00018),(.001,.00028),(.002,.00040)):
        try:
            casts=[]
            for C in clippers:
                c=C.offset(pad,mf.JoinType.Miter)
                z=mf.Manifold.extrude(c,float(z1-z0+2.)).translate((0.,0.,z0-1.))
                need(z.status()==mf.Error.NoError and not z.is_empty(),'clipping prism')
                casts.append(z)
            clip=mf.Manifold.batch_boolean(casts,mf.OpType.Add)
            cut=(A-clip).simplify(tol)
            need(cut.status()==mf.Error.NoError and not cut.is_empty(),'solid trim')
            removed=A.volume()-cut.volume()
            need((removed<.085*A.volume()and removed<max(.02,actual*4.)+pad*(z1-z0)*100.)or removed<.001,'over-trim')
            v,f=mesh(cut);ids,names,ct=regular_groups(v,f)
            meta=dict(a['meta'],group_names=names,group_counts=ct)
            q=dict(a,v=v,f=f,groups=ids,mat='concrete',evidence='inferred',meta=meta)
            verify(q)
            if q['kind']=='building':
                q,r=lower(q,t)
                need(not r['state'].startswith('unsafe'),'ground on trim')
                verify(q)
            post=[pair(q,b)for b in mates]
            need(not any(p['positive'] for p in post),'residual volume')
            q['meta'].update(seam=dict(method='clip projected overlap using positive-volume contacts; building above slab in priority; stable source sort for equal roles',prior=intersects,
                     residual=post,xy_clearance_m=pad,simplification_m=tol,removed_before_reseating_m3=removed,removed_fraction=removed/A.volume(),prior_failures=log))
            return q
        except (ValueError,RuntimeError,sh.errors.GEOSException)as issue:log.append(dict(pad=pad,tolerance=tol,error=str(issue)[:600]))
    raise ValueError(str(log))
def update(site,src,dest):
    orig=inventory(site,src);index=load(src/site/'ready.json');prior=scan(orig);t=Terrain(site)
    need(index['terrain_sha']==t.version,'V3 mismatch')
    groups=defaultdict(list)
    for i,j in [(x['a'],x['b'])for x in prior['intersections']]:
        # Fixed ordering with no per-asset exceptions.
        if orig[i]['kind']=='building' and orig[j]['kind']=='other':i,j=j,i
        elif orig[i]['kind']==orig[j]['kind']and i<j:i,j=j,i
        groups[i].append(j)
    current=orig.copy();errors=[]
    for k,others in sorted(groups.items()):
        try:current[k]=clipping(orig[k],[current[h]for h in others],t)
        except ValueError as ex:
            print('ERROR',k,str(ex)[:280]);errors.append(dict(id=k,error=str(ex)))
    post=scan(current)
    save(dest/'report'/(site+'.json'),dict(site=site,terrain=t.version,prior=prior,proposed={k:q['meta']['seam']for k,q in current.items()if 'seam'in q['meta']},post=post,errors=errors))
    print(site,'prior',len(prior['intersections']),'n_trimmed',len(groups)-len(errors),'post',len(post['intersections']),'failed',len(errors))
    need(not errors and not post['intersections'],'residual overlaps')
    root=dest/'base'
    need(not(root/site).exists(),'fresh base')
    for row in index['objects']:
        k=row['id'];q=current[k]
        if 'seam'in q['meta']:
            row.update(n_f=len(q['f']),n_v=len(q['v']),group_count=int(q['groups'].max()),bbox=bbox(q),seam=True)
        p=emit(root,q)
        if 'seam'not in q['meta']:need(row['sha256']==sha(p),'unchanged split changed bytes')
        row.update(sha256=sha(p))
    index.update(stage='base contact and overlap resolved',prior=str(src),contact_report=sha(dest/'report'/(site+'.json')))
    save(root/site/'ready.json',index)
if __name__=='__main__':
    dest=M/sys.argv[1]
    need(dest.parent.resolve()==M,'internal path')
    for s in SITES:
        if not(dest/'base'/s/'ready.json').exists():
            try:update(s,BASE,dest)
            except ValueError as issue:print('site error',s,issue)
    need(all((dest/'base'/s/'ready.json').is_file()for s in SITES),'unfinished sites')
