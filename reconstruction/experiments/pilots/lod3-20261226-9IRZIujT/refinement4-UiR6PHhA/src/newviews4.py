"""Private proof plates. Source photos only from primary camera rows used by the matching assembly.
Draw the real added meshes in a separate showcase. Keep the matched comparison version untouched."""
from draw4 import draw,scene,isolated,bgr,unit,webp,vertices
from ownership4 import read_release,read_assembly,write
from project4 import make,render
from registry4 import *
from physical4 import Z
from rays4 import left
import cv2,numpy as np
cv2.setNumThreads(1)
def box(image,a,b):
    w,h=486,350
    center=(a+b)*.5;size=b-a
    scale=min((w-22)/max(size[0],26.),(h-22)/max(size[1],23.))/1.62
    shift=np.r_[w,h]*.5-center*scale
    M=np.array([[scale,0.,shift[0]],[0.,scale,shift[1]]],dtype='f')
    out=cv2.warpAffine(image,M,(w,h),flags=cv2.INTER_CUBIC,borderValue=(44,48,45))
    pa,pb=np.rint(np.array([a,b])*scale+shift).astype(int)
    for dx in [0,1]:
        for dy in [0,1]:
            pt=np.array([(pa,pb)[dx][0],(pa,pb)[dy][1]])
            for vec in [((1-2*dx)*15,0),(0,(1-2*dy)*15)]:
                cv2.line(out,pt,pt+vec,(15,21,22),4,cv2.LINE_AA)
                cv2.line(out,pt,pt+vec,(34,229,255),2,cv2.LINE_AA)
    return out
def depict(o,combined,slot):
    if o['kind']=='ridge_cover':
        ev=o['evidence'];d=unit(np.r_[np.array(ev['segment']['b'])[:2]-ev['segment']['a'][:2],0.])
        p=vertices(o['parts'][1]);q=p[:24].mean(0)+d*.15
        target=q+np.array([[ix,iy,iz]for ix in [-.23,.23]for iy in [-.23,.23]for iz in [-.14,.14]])
        eye=unit(-.9*d+.31*np.cross(d,Z)+.69*Z)
        img,notes=draw(combined,target,eye,width=486,height=350,pad=1.08,aa=1.7)
        need(any(v[0]==slot for v in notes['tips']),'hidden crest detail')
        return img
    view=isolated([o],[o['id']]);pts=view[0]
    if o['kind']=='rooflight':
        n=np.array(o['evidence']['normal'])
        d=n+np.r_[.47,-.86,.04]
        if d[2]<.34:d[2]=.52
    else:d=np.r_[.45,-.78,.59]
    return draw(view,pts,d,width=486,height=350,pad=1.17,aa=1.7)[0]
def overview(h,objects,members):
    allscene=scene(h,objects);colors=allscene[3];ids=allscene[2]
    colors[np.isin(ids,members)]=bgr('13dedc')
    base=h['v'][np.unique(h['f'])]
    xyz=np.vstack([base,*[vertices(p)for j in members for p in objects[j]['parts']]])
    candidates=[]
    for eye in (np.r_[.31,-.6,1.52],np.r_[-.14,.29,1.19],np.r_[.12,-.02,3.68]):
        im,info=draw(allscene,xyz,eye,1008,675,1.11,aa=1.34)
        tips={objects[v[0]]['id']:v[1:]for v in info['tips'] if v[0]in members}
        candidates.append((len(tips),sum(min(500,v[2])for v in tips.values()),im,tips))
        if len(tips)==len(members)and all(v[2]>49 for v in tips.values()):break
    n,s,im,tips=max(candidates,key=lambda q:q[:2])
    need(n>0,'all hidden')
    return allscene,im,tips
def building(k,m,h,objects,dest):
    members=[i for i,o in enumerate(objects)if o['state']=='attachment_candidate']
    q=DATA/k;src=load(q/'source.json');records={o['i']:o for o in load(q/'primary.json')['rows']}
    def show(name,img):
        f=dest/(name+'.webp')
        webp(f,img,1400)
        return dict(file=name,sha=digest(f))
    chosen={j:set(objects[j]['evidence']['frame_ids'])for j in members}
    projections={j:[]for j in members}
    points={j:np.vstack([vertices(p) for p in objects[j]['parts']])for j in members}
    surf=make(h,objects)
    for i in sorted(set().union(*chosen.values())):
        rec=records[i];p=q/'primary'/rec['file'];name=rec['name']
        need(digest(p)==rec['sha'] and views.get_role(name)=='primary' and rec['source']==src['receipts'][name],'role or image changed')
        with np.load(p)as dataset:C=dict(dataset)
        depth,ids=render(C,surf)
        H,W=C['shape']
        for j,allowed in chosen.items():
            if i not in allowed:continue
            uv,z=views.project(C,points[j])
            if min(z)<.1 or not np.isfinite(uv).all():continue
            a,b=uv.min(0),uv.max(0);w,t=b-a
            if min(w,t)<1.45 or max(w,t)<4:continue
            # Rank by visible area in the physical assembly and frame margins.
            used=int((ids==j).sum());inside=float(np.maximum(0.,np.minimum(b,[W,H])-np.maximum(a,0.)).prod()/(w*t))
            if used<3 or inside<.49:continue
            score=(min(.84,used/(w*t))+.08)**.31*used**.34*inside
            v=unit(C['C']-points[j].mean(0))
            projection=dict(i=i,projected=used,rect=[a,b],visibility=inside)
            projections[j].append((score,v,box(C['rgb'],a,b),projection))
    slug='n_'+k.replace('/','_')
    combined,img,pins=overview(h,objects,members)
    row=dict(key=k,overview=show(slug,img),markers=pins,extra=[],base=m['group_count']-len(members))
    for j in members:
        o=objects[j];ev=o['evidence'];uid=slug+'_'+o['id'];img=depict(o,combined,j)
        measures=ev['measurement']
        specs={p:ev[p]for p in ('length','width_prior','width','height','plan_size','upstand_prior','normal','depth','depth_rise','rise','shape_prior','seat_error')if p in ev}
        specs.update({p:measures[p]for p in ['row_count','edge_offset','angular_baseline']if p in measures})
        obj=dict(id=o['id'],kind=o['kind'],frames=ev['frame_ids'],specs=specs,parts=len(o['parts']),model=show(uid,img),photos=[])
        pool=projections[j];selected=[]
        while pool and len(selected)<3:
            def score(pack):
                gap=min([np.linalg.norm(pack[1]-w)for w in selected]or [1.])
                return pack[0]*(.31+min(.91,gap))
            ix=max(range(len(pool)),key=lambda i:score(pool[i]))
            _,v,im,projection=pool.pop(ix)
            selected.append(v)
            obj['photos'].append(dict(show(uid+'_p'+str(len(selected)),im),**projection))
        need(obj['photos'],'empty projection '+uid)
        row['extra'].append(obj)
    return row
def run(label):
    out,seal=read_release(label);ledger=load(out/'additions.json')
    need(digest(out/'additions.json')==seal['additions'],'no valid ledger')
    dest=D/'docs'/('views_'+label);dest.mkdir(exist_ok=True)
    rows={};tally=Counter()
    for k in ledger['accepted']:
        p=dest/(k.replace('/','_')+'.json')
        if p.is_file():
            rec=load(p);need(rec['assembly']==seal['keys'][k]['assembly'],'stale plate')
        else:
            m,h,objects=read_assembly(out,seal,k)
            rec=building(k,m,h,objects,dest);rec['assembly']=seal['keys'][k]['assembly']
            write(p,rec)
        need([o['id']for o in rec['extra']]==[a['id']for a in ledger['accepted'][k]],'missing additional unit')
        rows[k]=rec
        tally.update(len(o['photos'])for o in rec['extra'])
        print(now(),k,len(rec['extra']),'markers',len(rec['markers']),flush=True)
    write(dest/'rows.json',dict(lock=digest(out/'locked.json'),summary=tally,rows=rows))
    print('COMPLETED',len(rows),tally)
if __name__=='__main__':run(sys.argv[1])
