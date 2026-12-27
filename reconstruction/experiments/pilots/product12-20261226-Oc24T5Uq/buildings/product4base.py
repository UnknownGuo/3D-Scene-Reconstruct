"""One release directory for sealed stage 1 and overlaid stage 2."""
from fuse import *
from seam import update,clipping
from ground import process
from seat import seat
def release(src,dest,site):
    objs=inventory(site,src);idx=load(src/site/'ready.json');out=dest/'base'/site;need(not out.exists(),'new base only')
    t=Terrain(site);log={};n=0
    for row in idx['objects']:
        k=row['id'];x=objs[k];q=x
        if x['kind']=='building' and len(split(x['v'],x['f']))>1:
            q=joined(x,t)
            need(len(split(q['v'],q['f']))==1,'residual disconnected shells')
            n+=1
        row['bbox']=bbox(q);row.update(n_v=len(q['v']),n_f=len(q['f']),group_count=len(q['meta']['group_names']))
        qa=closure(q,t);need(qa['worst']<=.001,'rim')
        for cast in (lambda v:v,f32):
            vf=check(cast(q['v']),q['f']);need(vf['ok']and not vf['duplicate_positions'],'not closed')
        log[k]=dict(contact=qa,weld=q['meta'].get('weld'))
        row['sha256']=sha(emit(dest/'base',q));objs[k]=q
    volumetric=scan(objs)
    affected=defaultdict(list)
    for r in volumetric['intersections']:affected[r['a']].append(r['b'])
    if affected:
        save(dest/'basechecks'/(site+'_before_repeat.json'),volumetric)
        for k,neighbors in affected.items():
            q=clipping(objs[k],[objs[n]for n in neighbors],t)
            q,qa=reseat(q,t)
            need(len(split(q['v'],q['f']))==1 and qa['worst']<=.001,'post-weld cleanup')
            row=next(r for r in idx['objects']if r['id']==k)
            row['bbox']=bbox(q);row.update(n_v=len(q['v']),n_f=len(q['f']),group_count=len(q['meta']['group_names']))
            row['sha256']=sha(emit(dest/'base',q));objs[k]=q
            log[k].update(post_fusion_trim=q['meta']['seam'],contact=qa)
        volumetric=scan(objs)
    need(not volumetric['intersections'],volumetric)
    save(dest/'basechecks'/(site+'.json'),dict(site=site,objects=log,neighbors=volumetric))
    idx.update(stage='base on final terrain, non-overlap resolved and abutting roof/body welded',prior=str(src),welded=n)
    save(out/'ready.json',idx)
    print(site,len(objs),n,'welds')
if __name__=='__main__':
    dest=M/sys.argv[1];src=M/sys.argv[2]/'base'
    for s in SITES:
        if not (dest/'base'/s/'ready.json').exists():release(src,dest,s)
