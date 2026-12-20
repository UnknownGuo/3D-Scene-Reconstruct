"""High-res re-identification on geometry-triggered projections; no top-K by frame.
Each instance keeps its own localized bitmap, camera and source rectangle.
"""
from clockwork import *
from pilot_gpu import start,encode
from collections import defaultdict,Counter
import sys,time,torch
def describe(gi,r,method):
    return hashlib.sha256(json.dumps([int(gi),r,method,meta['config_sha256'],receipt(gi)['source_sha256'],'crops-v1']).encode()).hexdigest()[:26]
def tasks(stage):
    ts=get(V/stage/'tiles.json');tasks=[]
    allowed=set(get(V/stage/'crop_cells.json')) if stage=='pilot' else None
    for tile in ts:
        if allowed is not None and tile['id'] not in allowed:continue
        if not tile['inspect']:continue
        for idx,x in enumerate(tile['views']):
            # Frame and rect are generated only from grid cells, terrain height and training cameras.
            gi=x['gi'];r=x['rect']
            if min(np.array(r[2:])-r[:2])<250:continue
            for mode in (['native','coarse'] if stage=='pilot' else ['native']):
                name=describe(gi,r,mode)
                tasks.append(dict(name=name,gi=gi,rect=r,mode=mode,cell=tile['id'],rank=idx))
    if stage!='pilot':
        for key in sorted(cams,key=int):
            q=get(path(key))
            if q['box_labels'].count('vehicle')<15:continue
            gi=int(key);r=[0,0,*q['source_wh']]
            name=describe(gi,r,'restore')
            tasks.append(dict(name=name,gi=gi,rect=r,mode='restore',cell='whole',rank=-1))
    return tasks
def process(instance,source_image,low,pack):
    m,proc,gd,pred=pack
    t=time.time();gi=instance['gi'];r=instance['rect'];a,b,c,d=r
    cls=m.CID['vehicle'];method=instance['mode']
    if method=='restore':
        img=low
        boxes,labs,scs=m.detect_frame(img,proc,gd,True)
    else:
        crop=source_image[b:d,a:c]
        if method=='coarse':
            # Equal field of view: degrade the crop using the same full-frame sampling ratio.
            crop=cv2.resize(crop,(max(1,round((c-a)/4)),max(1,round((d-b)/4))),interpolation=cv2.INTER_AREA)
        img=np.ascontiguousarray(crop)
        boxes,labs,scs=m.dedup_boxes(*m.detect_boxes(img,proc,gd,True))
    out=[]
    if len(boxes):
        pred.set_image(img)
        for i,box in enumerate(boxes):
            assert labs[i]==cls
            out.append(dict(box=box,label='vehicle',score=scs[i],mask=encode(pred,box,img.shape)))
    assert len(out)==len(boxes)
    return dict(gi=gi,crop=r,frame=[img.shape[1],img.shape[0]],mode=method,source=receipt(gi)['source_sha256'],config=meta['config_sha256'],det=out,elapsed=round(time.time()-t,4))
def main(stage):
    root=V/stage;ids=tasks(stage)
    dump(root/'tasks.json',ids)
    cache=V/'cache/crops';cache.mkdir(exist_ok=True,parents=True)
    todo=defaultdict(list);n=0
    for x in ids:
        p=cache/(x['name']+'.json')
        if p.exists():
            d=get(p)
            assert d['source']==receipt(x['gi'])['source_sha256'] and d['crop']==x['rect'] and d['config']==meta['config_sha256']
            continue
        todo[x['gi']].append(x);n+=1
    print('planned',len(ids),len(todo),n,Counter(i['mode'] for i in ids),flush=True)
    if not n:return
    m,proc,gd,pred=start();m.MAX_PER_CLASS=m.MAX_BOXES=sys.maxsize
    # The final batch in the original seven labels is vehicle alone.
    assert m.cls_list[-1]=='vehicle' and len(m.cls_list)%m.CHUNK==1
    m.cls_list=['vehicle']
    n0=0;start_t=time.time()
    def order(k):
        return (not any(q['mode']=='restore' for q in todo[k]),-get(path(k))['box_labels'].count('vehicle'),k)
    for gi in sorted(todo,key=order):
        im=rgb(gi);low=cv2.resize(im,tuple(get(path(gi))['model_wh']),interpolation=cv2.INTER_AREA)
        boxes=0
        for x in todo[gi]:
            p=cache/(x['name']+'.json')
            record=process(x,im,low,(m,proc,gd,pred))
            if x['mode']=='restore':
                obj=get(path(gi));bb=[b for b,k in zip(obj['box_xyxy'],obj['box_labels']) if k=='vehicle']
                record['replay']=bb==[[round(v,2) for v in z['box']] for z in record['det'][:len(bb)]]
                if not record['replay']:print('cap replay diff',gi,flush=True)
            record['mb']=int(torch.cuda.max_memory_allocated()/2**20)
            dump(p,record);n0+=1;boxes+=len(record['det'])
        print(f'{gi} {n0}/{n}',round(time.time()-start_t,1),boxes,record['mb'],flush=True)
if __name__=='__main__':main(sys.argv[1])
