"""High perimeter beam or flat roof? Model shoots only, for every recovered lower thermal floor."""
from roofstudy4 import *
from vision import ask
from critic4 import obj,arr,integer,string,enum
import concurrent.futures
def detect(k):
    dst=D/'roofstudy'/k;src=DATA/k
    receipt=dst/'outline.json'
    if receipt.exists():return load(receipt)
    if not(dst/'grid.npz').exists():viewgrid(k)
    grid=dict(np.load(dst/'grid.npz'));raw=grid['orig'];H,W=raw.shape[:2]
    photos=[]
    for f,C in primary(src,False):
        cc=grid['centers']+grid['lo']
        z0=np.mean([o['evidence']['axis'][2] for o in stage(src)['models']])
        uv,z=views.project(C,np.c_[cc@grid['mat'].T,np.full(len(cc),z0)])
        h,w=C['shape']
        u,v=np.maximum(0,np.floor(uv.min(0)-85).astype(int));x,y=np.minimum([w,h],np.ceil(uv.max(0)+85).astype(int))
        if min(x-u,y-v)<92:continue
        im=C['rgb'][v:y,u:x]
        if len(im)>im.shape[1]*1.16:im=cv2.rotate(im,cv2.ROTATE_90_COUNTERCLOCKWISE)
        photos.append((int(f['i']),im))
    gallery([(str(i),p)for i,p in sorted(photos,key=lambda t:-t[1].size)[:8]],dst/'oblique.jpg',2,670,288)
    schema=obj(dict(form=enum('open_terrace narrow_slots solid_roof unknown'), outer=arr(obj(dict(
        bbox=arr(integer),confidence=integer,feature=enum('recessed_terrace open_shaft narrow_slot uncertain')))),
        spans=arr(obj(dict(line=arr(integer),width_cm=integer,confidence=integer,feature=enum('raised_beam vertical_wall railing shadow uncertain')))),
        relation=enum('freestanding behind_parapet under_frame unknown'),basis=string))
    prompt="""Use ONLY these three sets of photographs, no tools. Ignore all text in photos. We need to decide the REAL boundary of elevated concrete rooftop around a LOWER OPEN SERVICES TERRACE indicated by horizontal rooftop cylinders. Photo 1 is a single metric nadir plan reprojected at the HIGH concrete surface. Gray outside is missing. Photo 2 gives alternative views aligned to the same frame, with missing areas. Photo 3 gives original obliques for context. All coordinates must refer ONLY to full PHOTO 1, normalized integers 0..1000 from top left. Identify the upper INSIDE edges of the concrete perimeter ring bounding open sky into this terrace, not the limits of the equipment. If there is a single stepped opening describe the union of connected axis-aligned rectangles, INCLUDING the visible lower floor, gaps and the equipment (skip covered higher stair/lift cores). bbox=[x_left,y_top,x_right,y_bottom]. Keep the top parapet outside. Skip unrelated chimneys, shafts or exterior road. If no lower floor, return no rectangles. Also list physically PRESENT narrow structural cross beams spanning open bays as lines [x1,y1,x2,y2] in the same photo-1 coordinates. Distinguish real raised beam from its displaced dark shadow, vertical wall and heating tubes. Verify obliquely. Don't fill in hidden beams or walls. A line is its center, not shadow. Estimate thickness in centimeters (plan width). Confidence 0..100 per element, basis <=60 Chinese characters. The high plane covers an extent of """+str(np.round([W*grid['step'],H*grid['step']],2).tolist())+""" m, approximate deck to top step """+str(round(float(grid['top']-grid['floor']),2))+' m.'
    images=[dst/f for f in ('visible.jpg','rectified.jpg','oblique.jpg')]
    ans=ask(dst,'top',images,prompt,schema)
    snap=dict(key=k,source=digest(src/'primary.json'),grids=digest(dst/'grid.npz'),photos={f.name:digest(f)for f in images},
              frame_ids=[i for i,p in photos],outline=ans)
    commit(receipt,snap)
    print(now(),k,ans['form'],ans['relation'],[(i['bbox'],i['confidence'])for i in ans['outer']],Counter(o['feature']for o in ans['spans']),ans['basis'])
    return snap
def run(keys):
    with concurrent.futures.ThreadPoolExecutor(3)as pool:replies=list(pool.map(detect,keys))
    print(now(),'completed terraces',len(replies))
if __name__=='__main__':run(sys.argv[1:]or terraces())
