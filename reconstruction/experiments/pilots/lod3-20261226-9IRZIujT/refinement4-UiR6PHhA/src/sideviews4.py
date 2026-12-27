"""Display-only. Supplement short component sheets with actual modeling photographs from the
signed facade inventory. No refit, no change to confidence, score, frame ids or modeled geometry."""
from specimens4 import *
from collections import defaultdict
def augment(k,cam,out,seal):
    dst=asset(k)/'units';doc=load(dst/'units.json');stamp=digest(dst/'units.json');receipt=dst/'additional.json'
    if receipt.exists():
        before=load(receipt)
        need(before['initial']==stamp and all(digest(dst/f)==h for f,h in before['files'].items()),'extra views changed')
        return before
    saved={};rows={};q=DATA/k
    candidates=[i for i,m in enumerate(doc['rows'])if len(m['photos'])<3 and any('side'in z for z in m['photos'])]
    if candidates:
        a,g,obs=read_assembly(out,seal,k)
        need(doc['assembly']==seal['keys'][k]['assembly']and digest(q/'side_sources.json')==a['inputs']['side_sources.json'],'unsigned facade')
        sources=load(q/'side_sources.json')
        sc=make(g,obs)
        names={n:cam.index[n]for n in sources if all(j in sources[n]for j in ['image','depth'])}
        book={i:[]for i in candidates};points={};normals={};origin={};exclude={}
        for i in candidates:
            meta=obs[i]['evidence'];points[i]=np.vstack([vertices(p)for p in obs[i]['parts']])
            normals[i]=np.array(meta['plane_normal']);origin[i]=np.mean(points[i],0)
            exclude[i]={v['i']for v in doc['rows'][i]['photos']if 'i'in v}
        for n,index in names.items():
            need(views.get_role(n)=='primary'and cam.j['frames'][index]['role']=='modeling','not a primary source')
            C=cam.cams[n];height,width=C['shape']
            search=[]
            for i in candidates:
                if index in exclude[i]:continue
                direction=unit(C['C']-origin[i]);angle=direction@normals[i]
                if angle<.15:continue
                uv,depth=views.project(C,points[i])
                if min(depth)<.1:continue
                box=np.r_[uv.min(0),uv.max(0)];x,y,b,t=box
                if x<2 or y<2 or b>=width-2 or t>=height-2 or min(b-x,t-y)<4 or (b-x)*(t-y)<65:continue
                search.append((i,box,direction,angle))
            if not search:continue
            r=np.array([m[1]for m in search]);x,y=np.maximum(0,np.floor(r[:,:2].min(0)-4).astype(int));b,t=np.minimum([width,height],np.ceil(r[:,2:].max(0)+4).astype(int))
            # Use the whole signed photograph, even where the earlier roof crop ended at the eaves.
            z=cam.depth(n)[y:t,x:b];image0=cam.image(n);need(sources[n]==cam.receipts[n],'registered source receipt changed')
            K=C['K'].copy();K[:2,2]-=[x,y];d,idx=render(dict(C,K=K,shape=(t-y,b-x)),sc)
            for i,box,direction,angle in search:
                xa,ya,xb,yb=box
                area=(xb-xa)*(yb-ya);p=np.s_[max(0,int(ya)-y-1):int(yb)-y+2,max(0,int(xa)-x-1):int(xb)-x+2]
                mask=idx[p]==i;npx=int(mask.sum())
                if npx<max(18.,.13*area):continue
                reference=z[p][mask];prediction=d[p][mask];valid=hits(reference)
                agree=int((valid&(abs(reference-prediction)<.68)).sum())
                if agree<max(8,npx*.20):continue
                cited=index in obs[i]['evidence']['frame_ids']
                score=npx**.4*(.4+angle)*(1. if cited else .8)
                book[i].append((score,direction,boxphoto(image0,box),dict(i=index,pixels=npx,cited=cited,side_photo=True)))
        for i in candidates:
            if not book[i]:continue
            label=obs[i]['id'];p=dst/(label+'.webp');need(digest(p)==doc['files'][p.name],'base evidence sheet changed')
            sheet=cv2.imread(str(p));need(sheet.shape[:2]==(H,4*W),'unexpected sheet')
            earlier=doc['rows'][i]['photos'];extra=[];seen=[]
            for ent in earlier:
                if 'i'in ent:
                    n=cam.j['frames'][ent['i']]['name'];seen.append(unit(cam.cams[n]['C']-origin[i]))
            while len(earlier)+len(extra)<3 and book[i]:
                merit=lambda row:row[0]*(.45+min([.75]+[np.linalg.norm(row[1]-z)for z in seen]))
                j=max(range(len(book[i])),key=lambda m:merit(book[i][m]))
                score,direction,crop,tag=book[i].pop(j)
                seen.append(direction);extra.append(tag);slot=len(earlier)+len(extra)
                sheet[:,slot*W:(slot+1)*W]=crop
            final=dst/('side_'+label+'.webp');webp(final,sheet);saved[final.name]=digest(final)
            rows[label]=extra
    info=dict(key=k,initial=stamp,files=saved,extras=rows)
    write(receipt,info);return info
def complete(label):
    out,seal=read_release(label);count=Counter();totals=Counter()
    for s in sorted({k.split('/')[0]for k in seal['keys']}):
        cam=host(s)
        for k in seal['keys']:
            if k.split('/')[0]!=s:continue
            rep=augment(k,cam,out,seal);x=rep['extras']
            if x:
                n=sum(len(t)for t in x.values());count.update({'cases':1,'units':len(x),'photos':n})
                print(k,'added',len(x),n,flush=True)
            for m in load(asset(k)/'units'/'units.json')['rows']:
                q=m['photos']+x.get(m['id'],[])
                need(0<len(q)<=3 and len(set(v['i']for v in q if 'i'in v))==sum('i'in v for v in q),'duplicate photo')
                totals[len(q)]+=1
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    write(D/'docs/extra_photos.json',dict(summary=count,counts=totals))
    print('END',count,totals)
if __name__=='__main__':complete(sys.argv[1])
