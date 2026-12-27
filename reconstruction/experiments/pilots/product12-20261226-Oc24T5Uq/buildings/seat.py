"""Independent reclassification after sitting, so steep underside triangles never hide a new edge."""
from overlap import *
def closure(q,t):
    if q['meta']['subtype'] not in ('building','canopy'):return dict(status='elevated',worst=0.,samples=0)
    result=[]
    for mode,cast in [('f64',lambda v:v),('f32',f32)]:
        v,f=cast(q['v']),q['f']
        rims=[x for _,x,d in classify(v,f,t) if d['adjacent_to_low'] and d['area']>1.e-7]
        need(rims,'ground supports')
        rim=np.vstack(rims)
        ii,ss,xy,z=breakpoints(v,rim,t)
        gap=xy[:,2]-z
        result.append(dict(mode=mode,n=len(z),segments=len(rim),gap_max=gap.max(),above1cm=int((gap>.01).sum())))
    return dict(status='seated',worst=max(x['gap_max']for x in result),samples=sum(x['n']for x in result),detail=result)
def reseat(q,t):
    old=closure(q,t)
    if old['worst']<=.001:return q,old
    steps=[];start=q['v'].copy();e=old
    for i in range(12):
        out,record=lower(q,t)
        need(not record['state'].startswith('unsafe'),'support update')
        e=closure(out,t)
        q=out
        steps.append(dict(shift=record,post=e))
        if q['v'].shape==start.shape and e['worst']<=.001:break
    need(e['worst']<=.001,('unclosed rim',e))
    q['meta'].update(reclassified=dict(before=old,steps=steps,total_lower=float((start[:,2]-q['v'][:,2]).max())))
    return q,e
def seat(src,dest):
    for s in SITES:
        obj=inventory(s,src);idx=load(src/s/'ready.json');need(not(dest/'base'/s).exists(),'new seat root')
        t=Terrain(s);log={}
        for row in idx['objects']:
            k=row['id'];q=obj[k]
            x,proof=reseat(q,t)
            if 'reclassified'in x['meta']:print('reseated',s,k,len(x['meta']['reclassified']['steps']),proof['worst'])
            row['bbox']=bbox(x);row['group_count']=int(x['groups'].max());row['sha256']=sha(emit(dest/'base',x))
            obj[k]=x;log[k]=proof
        cross=scan(obj);need(not cross['intersections'],cross['intersections'])
        save(dest/'checks'/(s+'.json'),dict(objects=log,cross=cross))
        idx.update(stage='sealed, paired, reclassified',terrain_sha=t.version)
        save(dest/'base'/s/'ready.json',idx)
        print('done',s,len(obj))
if __name__=='__main__':seat(M/sys.argv[1]/'base',M/sys.argv[2])
