"""Private native-resolution evidence pairs, never upload to public media."""
import sys,itertools,json,zlib,base64
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image,ImageDraw
from core import load,save,sha,req,sites
from observations import geometry
from intake import frame
from reconstruct import F
cv2.setNumThreads(1)

@lru_cache(2)
def active(site):return geometry(site)

@lru_cache(5)
def masks(part):
    p=F/'pred'/(part+'.jsonl');req(sha(p)==load(p.with_suffix('.ok'))['sha256'],'mask digest')
    return {r['key']:r for r in map(json.loads,p.read_bytes().splitlines())}


def render(site,item,root):
    info=item['evidence'];code=item['id'];root.mkdir(parents=True,exist_ok=True)
    views=[];cams=active(site);candidates=[(s,v) for s,v in zip(info['supports'],info['reproject']) if v['inlier']]
    pair=max(itertools.combinations(candidates,2),key=lambda z:1-np.dot(z[0][0]['view'],z[1][0]['view'])+.4*(z[0][0]['score']+z[1][0]['score']))
    for num,(s,v) in enumerate(pair):
        cam=cams[s['sequence']];ref=frame(site,cam);r=masks(s['batch'])[ref['key']]
        req(ref['sha256']==s['source_sha']==r['sha256'] and s['name']==cam['name']==v['name'],'wrong evidence image')
        m=r['instances'][s['index']];x,y,X,Y=m['bounds'];pad=max(42,round(max(X-x,Y-y)*.16))
        h,w=ref['shape'];crop=(max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad))
        with Image.open(ref['photo']) as im:raw=im.convert('RGB').crop(crop)
        mask=np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(m['bits'])),'u1'),count=(Y-y)*(X-x)).reshape(Y-y,X-x)
        req(int(mask.sum())==m['pixels'],'missing mask')
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        overlay=np.array(raw);cv2.drawContours(overlay,contours,-1,(0,235,245),1,offset=(x-crop[0],y-crop[1]))
        line=np.rint(np.array(v['line_px'])-crop[:2]).astype(int);cv2.line(overlay,*line,(255,190,32),1,cv2.LINE_AA)
        a=f'{code}_{num}_raw.png';b=f'{code}_{num}_mask.png';raw.save(root/a);Image.fromarray(overlay).save(root/b)
        views.append(dict(name=s['name'],role='modeling',photo_sha=ref['sha256'],camera_index=s['sequence'],
                  crop=crop,original=a,overlay=b,score=s['score'],mask_index=s['index'],batch=s['batch'],coverage=v['coverage_3p5_px']))
    return dict(site=site,id=code,kind=item['kind'],views=views)

if __name__=='__main__':
    src=F/sys.argv[1];dest=F/sys.argv[2];req(dest.resolve().is_relative_to(F),'evidence scope')
    for site in sites:
        objs=load(src/site/'patch.json')['extras'];recs=[]
        for kind in sorted({o['kind'] for o in objs}):
            group=sorted([o for o in objs if o['kind']==kind],key=lambda r:r['evidence']['residual_m'])
            for item in (group[0],group[-1]) if len(group)>1 else (group[0],):recs.append(render(site,item,dest/site))
        save(dest/site/'pairs.json',dict(legend='cyan: actual SAM3 mask. amber: projected central 80 percent of measured axis, not a surface or independent verification.',pairs=recs))
        print(site,len(recs),flush=True)
