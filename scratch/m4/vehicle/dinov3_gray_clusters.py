#!/usr/bin/env python3
"""CPU DINOv3 clustering for train-only voted vehicle crops; no winner is auto-approved."""
import argparse,csv,hashlib,json,math,os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import cv2

def box_iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def quality_score(r):
    area=max(1,float(r.get('component_area_px') or 0))
    return float(.34*float(r.get('bbox_iou') or 0)+.28*float(r.get('sam_box_iou') or 0)+
                 .22*float(r.get('visible_ratio') or 0)+.08*float(r.get('mask_confidence_mean') or 0)+
                 .08*min(1.,math.log1p(area)/math.log1p(100000)))

def deduplicate(rows, duplicate_iou=.18):
    """Within a shared camera and SAM box, mark overlapping lower-quality face fragments."""
    by={}
    for r in rows:
        by.setdefault((str(r['global_index']),str(r['sam_box_index'])),[]).append(r)
    kept=[]; marked=[]
    for key,group in sorted(by.items()):
        group=sorted(group,key=lambda r:(quality_score(r),str(r['instance_id'])),reverse=True)
        winners=[]
        for r in group:
            b=json.loads(r['projected_bbox'])
            prev=next((q for q in winners if box_iou(b,json.loads(q['projected_bbox']))>=duplicate_iou),None)
            if prev:
                x=dict(r); x['dedup_status']='fragment_duplicate'; x['duplicate_of']=prev['instance_id']; x['dedup_iou']=round(box_iou(b,json.loads(prev['projected_bbox'])),5); marked.append(x)
            else:
                x=dict(r); x['dedup_status']='unique'; x['duplicate_of']=''; x['dedup_iou']=0.; winners.append(x); kept.append(x)
    return kept,marked

def canonical_views(gray,mask,size=256):
    """PCA-align the vehicle long axis, preserve aspect ratio, and emit 0/180-degree gray views."""
    g=np.asarray(gray.convert('L')); m=np.asarray(mask.convert('L'))>127
    if g.shape!=m.shape: raise ValueError('gray/mask shape mismatch')
    ys,xs=np.where(m)
    if len(xs)<20: raise ValueError('too few foreground pixels')
    x0,x1=xs.min(),xs.max()+1; y0,y1=ys.min(),ys.max()+1
    g=g[y0:y1,x0:x1]; m=m[y0:y1,x0:x1]
    pts=np.column_stack([xs-x0,ys-y0]).astype(np.float32)
    _,vecs,_=cv2.PCACompute2(pts,mean=None)
    angle=math.degrees(math.atan2(float(vecs[0,1]),float(vecs[0,0])))
    h,w=g.shape; rad=math.radians(angle); nw=int(math.ceil(abs(w*math.cos(rad))+abs(h*math.sin(rad)))); nh=int(math.ceil(abs(h*math.cos(rad))+abs(w*math.sin(rad))))
    M=cv2.getRotationMatrix2D((w/2,h/2),angle,1.0); M[0,2]+=(nw-w)/2; M[1,2]+=(nh-h)/2
    rg=cv2.warpAffine(g,M,(nw,nh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=127)
    rm=cv2.warpAffine(m.astype(np.uint8)*255,M,(nw,nh),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>127
    rg[~rm]=127
    side=max(nw,nh); canvas=np.full((side,side),127,np.uint8); cm=np.zeros((side,side),np.uint8)
    ox=(side-nw)//2; oy=(side-nh)//2; canvas[oy:oy+nh,ox:ox+nw]=rg; cm[oy:oy+nh,ox:ox+nw]=rm.astype(np.uint8)*255
    interp=cv2.INTER_AREA if side>size else cv2.INTER_CUBIC
    front=cv2.resize(canvas,(size,size),interpolation=interp); msmall=cv2.resize(cm,(size,size),interpolation=cv2.INTER_NEAREST)
    front[msmall==0]=127
    return [Image.fromarray(front),Image.fromarray(np.rot90(front,2).copy())],angle

def choose_k(X,kmin=2,kmax=8):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    n=len(X)
    if n<3: raise ValueError('need at least three instances to cluster')
    rows=[]; best=None
    for k in range(kmin,min(kmax,n-1)+1):
        labels=KMeans(n_clusters=k,random_state=0,n_init=20,algorithm='lloyd').fit_predict(X)
        sil=float(silhouette_score(X,labels,metric='euclidean'))
        counts=np.bincount(labels,minlength=k)
        small=float(np.sum(counts[counts<3])/n)
        score=sil-.04*small
        rows.append(dict(k=k,silhouette=sil,small_cluster_fraction=small,selection_score=score,cluster_sizes=counts.tolist()))
        if best is None or (score,-k)>(best[0],-best[1]): best=(score,k,labels)
    return best[1],best[2],rows

def run(args):
    m4=Path(args.m4); vehicle=m4/'vehicle'; out=m4/'clusters'; out.mkdir(parents=True,exist_ok=True)
    weight=m4/'models/dino/model.safetensors'; expected='2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040'
    actual=hashlib.sha256(weight.read_bytes()).hexdigest()
    if actual!=expected: raise ValueError(f'DINO checkpoint SHA256 mismatch: {actual}')
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=''; env['HF_HUB_OFFLINE']='1'; env['OMP_NUM_THREADS']='3'; env['OPENBLAS_NUM_THREADS']='1'
    os.environ.update(env)
    import torch,timm
    torch.set_num_threads(3); torch.set_num_interop_threads(1)
    model=timm.create_model('vit_small_patch16_dinov3',pretrained=False,checkpoint_path=str(weight)).eval()
    cfg=json.loads((m4/'models/dino/config.json').read_text())['pretrained_cfg']
    size=int(cfg['input_size'][-1]); mean=torch.tensor(cfg['mean']).view(1,3,1,1); std=torch.tensor(cfg['std']).view(1,3,1,1)
    rows=list(csv.DictReader(open(vehicle/'view_quality.csv',newline='')))
    if any(r.get('decision')=='accept' and r.get('split')!='train' for r in rows): raise ValueError('non-train accepted crop')
    accepted=[r for r in rows if r.get('decision')=='accept']
    if len(accepted)!=343: raise ValueError(f'expected exactly 343 frozen train crops, got {len(accepted)}')
    uniq,dups=deduplicate(accepted,args.duplicate_iou)
    (out/'deduplicated_views.csv').write_text('')
    for r in uniq+dups:
        r['quality_score']=round(quality_score(r),6)
    keys=sorted(set().union(*(r.keys() for r in uniq+dups)))
    with open(out/'deduplicated_views.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(uniq+dups)
    # Normalize every unique view and infer both axial orientations in CPU batches.
    tensors=[]; meta=[]; preview=out/'normalized'; preview.mkdir(exist_ok=True)
    for r in uniq:
        p=vehicle/r['gray_file']; mp=vehicle/r['mask_file']
        views,angle=canonical_views(Image.open(p),Image.open(mp),size)
        r['axis_angle_deg']=round(float(angle),4)
        for rot,im in enumerate(views):
            arr=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
            x=torch.from_numpy(arr).permute(2,0,1)
            x=(x.unsqueeze(0)-mean)/std
            tensors.append(x.squeeze(0)); meta.append((r,rot))
        views[0].save(preview/(r['instance_id']+f'_gi{r["global_index"]}_0.png'))
    feats=[]
    with torch.inference_mode():
        for start in range(0,len(tensors),args.batch):
            batch=torch.stack(tensors[start:start+args.batch])
            z=model(batch)
            if isinstance(z,(tuple,list)): z=z[0]
            z=torch.nn.functional.normalize(z.float(),dim=1)
            feats.extend(z.cpu().numpy())
    vec_by_view={}
    for (r,rot),z in zip(meta,feats):
        vec_by_view.setdefault((r['instance_id'],str(r['global_index'])),{})[rot]=z
    instance_vectors={}; records=[]
    for r in uniq:
        pair=vec_by_view[(r['instance_id'],str(r['global_index']))]
        v=pair[0]+pair[1]; v=v/max(np.linalg.norm(v),1e-12)
        instance_vectors.setdefault(r['instance_id'],[]).append((v,r))
    ids=sorted(instance_vectors); X=[]
    summaries=[]
    for iid in ids:
        arr=np.stack([v for v,_ in instance_vectors[iid]])
        v=arr.mean(axis=0); v=v/max(np.linalg.norm(v),1e-12); X.append(v)
        best=max((r for _,r in instance_vectors[iid]),key=lambda r:(quality_score(r),int(r['global_index'])))
        summaries.append(dict(instance_id=iid,global_index=best['global_index'],filename=best['filename'],rgba_file=best['rgba_file'],gray_file=best['gray_file'],mask_file=best['mask_file'],source_face_ids=best['source_face_ids'],view_count=len(arr),quality_score=round(quality_score(best),6),best_bbox_iou=best['bbox_iou'],best_sam_box_iou=best['sam_box_iou'],best_visible_ratio=best['visible_ratio']))
    X=np.asarray(X,dtype=np.float32)
    # A geometric prefilter identifies review-worthy cluster champions; never discards raw embeddings.
    valid=np.array([float(s['quality_score'])>=args.min_quality and float(s['best_bbox_iou'])>=args.min_geom_iou and float(s['best_sam_box_iou'])>=args.min_sam_iou for s in summaries])
    if valid.sum()<3: raise ValueError(f'only {valid.sum()} instances pass geometry quality filter')
    k,labels,krows=choose_k(X[valid],2,args.max_k)
    vi=np.flatnonzero(valid)
    for j,i in enumerate(vi): summaries[i]['cluster_id']=int(labels[j]); summaries[i]['geometry_status']='eligible'
    for i,s in enumerate(summaries):
        if not valid[i]: s['cluster_id']=''; s['geometry_status']='review_low_geometry_quality'
    cluster_rows=[]
    for c in sorted(set(labels.tolist())):
        members=[summaries[i] for i in vi if labels[np.where(vi==i)[0][0]]==c]
        champion=max(members,key=lambda x:(x['quality_score'],float(x['best_bbox_iou']),float(x['best_sam_box_iou'])))
        for s in members: s['cluster_champion_candidate']=champion['instance_id']
        cluster_rows.append(dict(cluster_id=int(c),member_count=len(members),champion_candidate=champion['instance_id'],champion_gi=champion['global_index'],champion_rgba=champion['rgba_file'],champion_gray=champion['gray_file'],candidate_score=champion['quality_score'],decision='review_only_not_production_winner'))
    with open(out/'instance_clusters.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(s.keys() for s in summaries)))); w.writeheader(); w.writerows(summaries)
    with open(out/'cluster_champions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cluster_rows[0])); w.writeheader(); w.writerows(cluster_rows)
    # ID-labeled montage of cluster champion crops and normalized mask-aware views.
    tiles=[]
    for c in cluster_rows:
        im=Image.open(vehicle/c['champion_rgba']).convert('RGB'); im.thumbnail((180,112))
        tile=Image.new('RGB',(220,150),'white'); tile.paste(im,((220-im.width)//2,4))
        ImageDraw.Draw(tile).text((4,122),f"C{c['cluster_id']} {c['champion_candidate']} gi{c['champion_gi']}",fill='black'); tiles.append(tile)
    cols=5; sheet=Image.new('RGB',(cols*220,math.ceil(len(tiles)/cols)*150),(215,215,215))
    for i,t in enumerate(tiles): sheet.paste(t,((i%cols)*220,(i//cols)*150))
    sheet.save(out/'cluster_champions_contact.jpg',quality=92)
    (out/'run_meta.json').write_text(json.dumps(dict(schema='m4.vehicle.dinov3_clusters.v1',checkpoint=str(weight),checkpoint_sha256=actual,model='vit_small_patch16_dinov3',device='cpu',cuda_visible_devices='',input_views=343,deduplicated_views=len(uniq),duplicate_fragments=len(dups),instances=len(ids),geometry_eligible=int(valid.sum()),selected_k=k,k_scores=krows,orientation_ambiguity='mean of DINO embeddings for long-axis-aligned 0/180 degree views',background='mid-gray',foreground='masked real grayscale',winner_policy='cluster champions are review candidates only; no production winner selected',config=cfg),indent=2)+'\n')
    print(json.dumps({'unique_views':len(uniq),'duplicate_fragments':len(dups),'instances':len(ids),'eligible':int(valid.sum()),'k':k,'clusters':cluster_rows},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--m4',default='/home/guo/data2/colmap_dense/m4_20261215')
    p.add_argument('--duplicate-iou',type=float,default=.18); p.add_argument('--min-quality',type=float,default=.35)
    p.add_argument('--min-geom-iou',type=float,default=.10); p.add_argument('--min-sam-iou',type=float,default=.10)
    p.add_argument('--max-k',type=int,default=8); p.add_argument('--batch',type=int,default=16)
    run(p.parse_args())
