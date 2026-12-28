"""Investigate unregistered TRAINING views only. No changes to maps, feature graph, registration count or assets."""
from coreio import *
from audit_photo import read,focal_cam,estimate,reference_rank,choose
from ingest import Counter
import sqlite3,cv2,pycolmap as pc
from functools import lru_cache
from PIL import Image
def graph(db,missing,reg):
    ids=dict(db.execute('select image_id,name from images'))
    evidence={n:[] for n in missing}
    for key,c in db.execute('select pair_id, rows from two_view_geometries'):
        a,b=pc.pair_id_to_image_pair(key)
        for j,i in [(a,b),(b,a)]:
            if ids[j] in evidence:evidence[ids[j]].append((ids[i],c))
    info={}
    for n in missing:
        pairs=evidence[n];targets=[(b,c) for b,c in pairs if b in reg]
        info[n]=dict(tested=len(pairs),against_model=len(targets),model_links=sum(c>=15 for _,c in targets),all_links=sum(c>=15 for _,c in pairs),model_peak=max([c for _,c in targets]+[0]))
    return info
def footprint(r):
    if 'x' not in r or 'y' not in r:return None
    if any(r.get(n) is None for n in ['gimbal_pitch','gimbal_yaw','rel_alt']):return [r['x'],r['y']]
    a=r['gimbal_pitch']
    if a> -10 or r['rel_alt']<=0:return None
    h=np.radians(r['gimbal_yaw']);d=r['rel_alt']/np.tan(-np.radians(a))
    return list(np.array([r['x'],r['y']])+d*np.array([np.sin(h),np.cos(h)]))
def nearest(t,seq):
    pos=footprint(t)
    if pos is None:return reference_rank(t,seq)
    usable=[(float(np.linalg.norm(np.subtract(footprint(q),pos))),q) for q in seq if footprint(q) is not None]
    usable=sorted(usable,key=lambda d:d[0])
    return list({r['name']:r for r in reference_rank(t,seq)+[q for _,q in usable[:22]]}.values())
def gap_map(root,missing):
    if not missing:return
    dst=root/'diagnostics';dst.mkdir(exist_ok=True)
    frames={f['name']:f for f in load(root/'source.json')['files'] if f['role']=='model'}
    w,h=362,272;nx=min(4,int(np.ceil(np.sqrt(len(missing)))))
    img=Image.new('RGB',(nx*w,((len(missing)+nx-1)//nx)*h),(242,246,246))
    for i,name in enumerate(missing):
        file=root/'photos'/name;require(name in frames and sha(file)==frames[name]['sha256'],'training only')
        with Image.open(file) as im:
            im.draft('RGB',(w-6,h-6));im.thumbnail((w-6,h-6));img.paste(im,((i%nx)*w+(w-im.width)//2,(i//nx)*h+(h-im.height)//2))
    img.save(dst/'unregistered.jpg',quality=92)
def registration_ledger(src, model):
    require(model["source"] == src["digest"] == fingerprint(src["files"]), "wrong model")
    frames = [row for row in src["files"] if row["role"] == "model"]
    allowed = {row["name"]: row for row in frames}
    missing, count, total = model.get("missing"), model.get("registered"), model.get("total")
    require(len(allowed) == len(frames) and isinstance(missing, list) and
            all(isinstance(n, str) and n in allowed for n in missing) and
            len(set(missing)) == len(missing), "invalid registration frame IDs")
    require(type(count) is int and type(total) is int and count >= 0
            and count + len(missing) == total == len(allowed), "registration denominator")
    return allowed


def check(root):
    out=root/'diagnostics/gaps.json'
    src=load(root/'source.json');model=load(root/'models.json')
    allowed = registration_ledger(src, model)
    missing = model["missing"]
    if not missing:
        save(out, dict(source=src["digest"], count=0, registered=model["registered"],
                       total=len(allowed), rows=[], state={}, script=sha(__file__)))
        return
    gap_map(root,missing)
    rec=pc.Reconstruction(root/'metric');m={rec.images[j].name:rec.images[j] for j in rec.reg_image_ids()}
    require(set(m) == set(allowed) - set(missing) and len(m) == len(rec.reg_image_ids()), 'model ledger')
    reg=[r for r in allowed.values() if r['name'] in m]
    with sqlite3.connect('file:'+str(root/'matches.db')+'?mode=ro&immutable=1',uri=True) as c:
        db_info=graph(c,missing,m)
        rows=[];cv2.setNumThreads(2)
        @lru_cache(maxsize=48)
        def prepare(name):
            srcxy,d=read(c,name);im=m[name]
            ids=np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D],np.int64)
            require(len(srcxy)==len(ids),'index difference')
            annotated=ids>=0
            if annotated.sum()<2:return None,None
            match=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=96))
            match.add([d[annotated]]);match.train()
            return match,ids[annotated]
        for name in missing:
            f=allowed[name];cv2.setRNGSeed(73)
            ref=nearest(f,reg)
            camrows=[r for r in reg if r['camera']==f['camera']]
            r=dict(name=name,graph=db_info[name],nominal_center=footprint(f),refs=[r0['name'] for r0 in ref])
            rows.append(r)
            if not camrows:r['pose']=dict(status='no camera');continue
            cam=m[camrows[0]['name']].camera;K,k=focal_cam(cam)
            pos,desc=read(c,name);found=[]
            for item in ref:
                flann,ids=prepare(item['name'])
                if flann is None or len(desc)==0:continue
                for a,b in flann.knnMatch(desc,k=2):
                    if a.distance<.74*b.distance:found.append((a.queryIdx,int(ids[a.trainIdx])))
            pairs=choose(found);xy=np.array([pos[j] for j,_ in pairs],float);xyz=np.array([rec.points3D[j].xyz for _,j in pairs],float)
            pred=estimate(xyz,xy,K,k,cam.width,cam.height)
            if pred['status']=='located' and 'x' in f:pred.update(geotag_error_m=np.linalg.norm(pred['C']-[f['x'],f['y'],f['z']]))
            r.update(features=len(pos),pose=pred)
            log(name,r['graph']['model_links'],len(pairs),pred['status'],pred.get('inliers',0))
    save(out,dict(source=src['digest'],count=len(missing),registered=len(m),total=len(allowed),state=Counter(t['pose']['status'] for t in rows),rows=rows,role='unregistered training images only. No supplement applied',script=sha(__file__)))
def grid(root,variant):
    data=load(root/'diagnostics/gaps.json')
    if not data['count']:return
    require(load(variant/'source.json')['digest']==data['source'],'different scene')
    ext=load(variant/'geometry/extent.json');o=np.array(ext['bounds'])[[0,2]]
    with np.load(variant/'assembly/land.npz') as f:
        obs=np.isin(f['src'],[1,3]);water=f['w']>0;fill=(f['src']>0)&~obs;active=obs|water|fill
    p=np.load(variant/'assembly/plane.npz')['good']
    vis=np.load(variant/'assembly/semantic_votes.npz')['support']>=2
    region=np.zeros_like(active)
    rows=[];total=0
    for r in data['rows']:
        if r['nominal_center'] is None:continue
        x,y=(np.array(r['nominal_center'])-o)/.5
        yi,xi=np.mgrid[int(y)-21:int(y)+22,int(x)-21:int(x)+22]
        disk=(yi+.5-y)**2+(xi+.5-x)**2<=20**2
        iy=yi[disk];ix=xi[disk];ok=(iy>=0)&(iy<p.shape[0])&(ix>=0)&(ix<p.shape[1])
        if not ok.any():
            rows.append(dict(name=r['name'],cells=len(iy),outside=len(iy),observed=0,placeholder=0));continue
        j=(iy[ok],ix[ok]);region[j]=True
        rows.append(dict(name=r['name'],cells=len(iy),outside=len(iy)-int(active[j].sum()),observed=int(obs[j].sum()),placeholder=int(fill[j].sum()),depth=p[j].sum(),semantic=vis[j].sum()))
        total+=1
    counts={k:int((region&mask).sum()) for k,mask in [('obs',obs),('water',water),('placeholder',fill),('active',active),('depth',p),('semantic',vis)]}
    report=dict(counts=counts,union=int(region.sum()),radius=10.,locations=total,scanned=len(data['rows']),observations=rows,scope='Nominal gimbal-centre intersection at the take-off plane, within grid. No inferred pose.')
    save(variant/'diagnostics/gap_coverage.json',report)
    log('nominal coverage',counts,'of',report['union'])
if __name__=='__main__':
    site=sys.argv[1];batch=sys.argv[2]
    if len(sys.argv)>3:grid(path_for(site,batch),path_for(site,sys.argv[3]))
    else:check(path_for(site,batch))
