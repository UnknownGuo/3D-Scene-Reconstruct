"""Image edge evidence after model lock. Same pose for both models.
The RGB edge metric is a diagnostic and is never used for fitting."""
from seal import *
from locate import locate
import cv2
from scipy import ndimage
from pixelcheck import render
from audit import part
from registered import fuse
import ingest
from assessment import table
def image_scores(path,pose,variants,names,offset):
    data=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    w,h=pose['size'];need(data.shape==(h,w),'EXIF axes')
    cam_K=np.array(pose['K']);scale=1440/max(w,h);h,w=round(h*scale),round(w*scale)
    K=cam_K.copy();K[:2]*=scale
    R=np.array(pose['R']);t=np.array(pose['t'])+R@offset
    cam=dict(K=K,R=R,t=t,shape=(h,w));y,x=np.mgrid[:h,:w]
    pts=np.c_[x.ravel()+.5,y.ravel()+.5,np.ones(h*w)]@np.linalg.inv(K).T
    r2=(pts[:,:2]**2).sum(1);pts[:,:2]*=(1+pose['k'][0]*r2[:,None])
    uv=(pts@cam_K.T)[:,:2].reshape(h,w,2).astype('f')-.5
    good=(uv[:,:,0]>=4)&(uv[:,:,0]<data.shape[1]-4)&(uv[:,:,1]>=4)&(uv[:,:,1]<data.shape[0]-4)
    good[:4]=good[-4:]=False;good[:,:4]=good[:,-4:]=False
    im=cv2.remap(data,uv,None,cv2.INTER_LINEAR)
    edges=cv2.Canny(cv2.GaussianBlur(im,(5,5),1.),45,100,L2gradient=True)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    scores={};show=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    for key,(v,f,tags)in variants.items():
        depth,ii=render(cam,v,f)
        ids=np.zeros((h,w),int);hit=ii>=0;ids[hit]=tags[ii[hit]]
        contour=(ids>0)&(ndimage.minimum_filter(ids,3)!=ndimage.maximum_filter(ids,3))&good
        changed=contour&np.isin(ids,names)
        def metric(b):
            return dict(n=int(b.sum()),near3=int((dist[b]<=3.).sum()),median_px=float(np.median(dist[b])) if b.any()else None)
        scores[key]=dict(all=metric(contour),modified=metric(changed),building_pixels=int(((ids>0)&good).sum()),modified_pixels=int((np.isin(ids,names)&good).sum()))
        show[contour]=(0,151,255) if key=='base' else (187,232,19)
    return scores,show
def scenes(site):
    base=W/'products/phase3'/site
    d=base/'detail'/site;db=bundles(base/'coarse'/site);r=load(d/'layout.json')
    idx={k:j+1 for j,k in enumerate(sorted(load(d/'inventory.json')))}
    pts=dict(np.load(d/'native.npz'));copies={v:k for k,v in r['display_copies'].items()}
    modes=dict(base=db[2][0],review=next(iter(r['added_layers'].values())))
    out={}
    for name,values in modes.items():
        pieces=[];tags=[]
        for u in values:
            if u in r['created']:
                a=pts[u+'_v'];f=pts[u+'_f'];m=idx[r['created'][u]['parent_id']]
            else:
                u=copies.get(u,u);a,f=part(db,u);meta=db[0][u];m=idx.get(meta['parent_id'],0)if meta['cls']=='building'else 0
            pieces.append((a,f));tags.append(np.full(len(f),m,int))
        out[name]=(*fuse(pieces),np.concatenate(tags))
    return out,[idx[k]for k in r['inspect']],np.array(load(d/'job.json')['offset'])
def main(key):
    cfg,cat,root=settings(key);frozen=verify_result(root)
    seq=load(root/'source.json');data=seq['files'];qroot=Path(cat['root'])
    out=root/'evaluation';out.mkdir(exist_ok=True)
    need(not (out/'result.json').exists(),'first evaluation preserved')
    queries=[];digests={r['sha256']for r in data}
    for i,r in enumerate(cat['rows']):
        if r['role']!='check':continue
        q=qroot/r['rel_path'];need(q.resolve()==q and digest(q)==r['sha256'] and r['sha256'] not in digests,'query collision')
        raw=ingest.index_one(q,qroot)
        profiles=[u['camera'] for u in data if u['group']==raw['group']]
        raw.update(name='H%06d.JPG'%i,role='check',camera=profiles[0] if profiles else -1)
        queries.append(raw)
    need(len(queries)>0,'missing query group')
    poses=locate(root,seq,data,queries,out)
    save(out/'poses.json',poses)
    variants,names,offset=scenes(cfg['key'])
    result=[];sums=Counter()
    for row,q in zip(poses,queries,strict=True):
        need(row['name']==q['name'],'unpaired exposure')
        one=dict(name=row['name'],status=row['status'])
        if row['status']=='located':
            scores,image=image_scores(qroot/q['rel_path'],row,variants,names,offset)
            one.update(scores=scores,error_px=row['error'],support=row['coverage'])
            cv2.imwrite(str(out/(q['name']+'.png')),image)
            for mode,t in scores.items():
                for kind in ['all','modified']:
                    for m in ['n','near3']:sums[f'{mode}_{kind}_{m}']+=t[kind][m]
                for m in ['building_pixels','modified_pixels']:sums[mode+'_'+m]+=t[m]
        result.append(one)
    need(verify_result(root)==frozen and len(poses)==len(queries),'post-evaluation drift')
    doc=dict(scope=frozen['scope'],catalog=cfg['catalog_sha256'],input=len(queries),localized=sum(r['status']=='located'for r in result),
        registered=frozen['registered'],records=result,counts=sums,used_reserve=0,changes_after_check=0,
        interpretation='Visible building silhouettes near RGB edges within 3 px at 1440px. Counts vary by model. No independent metric or semantic ground truth.')
    save(out/'result.json',doc);table(out/'checks.csv',result);print('EVALUATION',doc['localized'],len(result),sums)
if __name__=='__main__':main(sys.argv[1])
