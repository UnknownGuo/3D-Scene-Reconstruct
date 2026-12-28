from common import *
from matcher import match
from macro7 import VOCAB
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.home() / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SegformerForSemanticSegmentation
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

PIPE = P
SAM_CKPT = str(Path(os.environ.get("RECON_SAM2",PIPE/"assets/sam2/sam2.1_hiera_large.pt")).expanduser())
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
CHUNK, TXT_TH, TILE_SIZE, TILE_FRAC, N_TILES = 3, 0.25, 1024, 0.6, 2
# v3 method (registered 2026-12-19): generic prompt substitution + threshold
# recalibration for the building class at fine-crop scale, driven by
# cross-scene evidence (village houses 0.30-0.46 at 2x crops, A-zone-large
# slabs calibrated the original 0.45). Applies to ALL sites equally.
PROMPT_OVERRIDE = {
    "building": ("residential building . apartment house . commercial building . "
                 "small house . house with pitched roof . village house"),
    # v4 (2026-12-19): woody prompt substitution — dev-window evidence:
    # crowns at 1600px obliques score 0.21-0.27 on the frozen prompt but
    # 0.49-0.68 with "tree" added at 2x fine crops (all three sites).
    "woody_vegetation": "tree canopy . individual tree . shrub hedge . tree"}
THRESH_OVERRIDE = {"building": 0.30}
MAX_PER_CLASS, MAX_BOXES = 15, 100
MASK_CAP_OTHER = 5
MAX_EDGE = 1600


def tile_rects(w, h, n, frac):
    tw, th = int(w * frac), int(h * frac)
    out = []
    for i in range(n):
        x0 = int((w - tw) * i / max(1, n - 1))
        y0 = int((h - th) * i / max(1, n - 1))
        out.append((x0, y0, x0 + tw, y0 + th))
    return out


def detect(rgb, proc, gd, classes,building,woody):
    """Whole-image + tiles gdino pass. Returns boxes with class/score."""
    H, W = rgb.shape[:2]
    scales = [(0, 0, W, H, 1.0)]
    for (x0, y0, x1, y1) in tile_rects(W, H, N_TILES, TILE_FRAC):
        scales.append((x0, y0, x1, y1, 1.0))
    fine = [(0, 0, 1.0), (W // 2, 0, 1.0), (0, H // 2, 1.0), (W // 2, H // 2, 1.0)]
    out = []
    with torch.autocast("cuda", dtype=torch.float16):
        classes_use=[]
        for c in classes:
            if not c["enabled"]:
                continue
            c=dict(c)
            if (c['class_id']==1 and building) or (c['class_id']==3 and woody):
                c['prompt']=PROMPT_OVERRIDE[c['label']]
            classes_use.append(c)
        classes = classes_use
        for ci in range(0, len(classes), CHUNK):
            chunk = classes[ci:ci + CHUNK]
            texts = " . ".join(c["prompt"] for c in chunk)
            ths = {id(c): max(TXT_TH, c["threshold"]) for c in chunk}
            match_label = lambda lab: match(chunk,lab)
            passes = list(scales)
            if any(c["label"] in ("building", "vehicle", "woody_vegetation") for c in chunk):
                passes += [(x0, y0, x0 + W // 2, y0 + H // 2, 0.5) for (x0, y0, _) in fine]
            for (x0, y0, x1, y1, sc) in passes:
                if sc == 0.5:  # fine crop: half-size region, 2x upscale
                    cw, ch = W // 2, H // 2
                    x1, y1 = x0 + cw, y0 + ch
                crop = rgb[y0:y1, x0:x1]
                im = Image.fromarray(crop)
                if sc == 0.5:
                    im = im.resize((im.size[0] * 2, im.size[1] * 2), Image.BILINEAR)
                    sx, sy = 0.5, 0.5
                elif max(im.size) > MAX_EDGE:
                    im.thumbnail((MAX_EDGE, MAX_EDGE))
                    sx, sy = (x1 - x0) / im.size[0], (y1 - y0) / im.size[1]
                else:
                    sx, sy = 1.0, 1.0
                inp = proc(images=im, text=[texts], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    res = gd(**inp)
                th_lo = TXT_TH
                outp = proc.post_process_grounded_object_detection(
                    res, input_ids=inp.input_ids, threshold=th_lo,
                    text_threshold=TXT_TH, target_sizes=[im.size[::-1]])
                t0 = outp[0]
                boxes = t0["boxes"].detach().cpu().numpy()
                scores = t0["scores"].detach().cpu().numpy()
                labels = t0["text_labels"] if "text_labels" in t0 else t0["labels"]
                for b, sc, l in zip(boxes, scores, labels):
                    c = match_label(l)
                    if c is None:
                        continue
                    bx = [x0 + b[0] * sx, y0 + b[1] * sy, x0 + b[2] * sx, y0 + b[3] * sy]
                    out.append({"zoom": sx==.5, "crop":[x0,y0,x1,y1],"cls": c["label"], "cid": c["class_id"], "score": float(sc),
                                "box": [round(float(v), 1) for v in bx]})
    return out
def filtering(raw,b,w=.4):
    overrides = {1: b, 3: w}
    limits = {c["class_id"]: overrides.get(c["class_id"], c["threshold"]) for c in VOCAB}
    disabled = {c["class_id"] for c in VOCAB if not c["enabled"]}
    out = [dict(q) for q in raw if q["cid"] not in disabled and q["score"] >= limits[q["cid"]]]
    kept, cnt = [], {}
    out.sort(key=lambda d: -d["score"])
    for d in out:
        k = d["cls"]
        if cnt.get(k, 0) >= MAX_PER_CLASS or len(kept) >= MAX_BOXES:
            continue
        # crude NMS: drop boxes heavily overlapping a better same-class box
        dup = False
        for e in kept:
            if e["cls"] != k:
                continue
            ix = max(0, min(e["box"][2], d["box"][2]) - max(e["box"][0], d["box"][0]))
            iy = max(0, min(e["box"][3], d["box"][3]) - max(e["box"][1], d["box"][1]))
            inter = ix * iy
            a1 = (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1])
            a2 = (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
            if inter > 0.55 * min(a1, a2):
                dup = True
                break
        if dup:
            continue
        kept.append(d)
        cnt[k] = cnt.get(k, 0) + 1
    return kept


def run(s,d,mp,out,names,proc,gd,pred,experiment):
 for n in names:
  check(n in mp,'image mismatch')
  target=out/(Path(n).stem+'.npz')
  if target.exists():raise FileExistsError(target)
  ts=time.time();rgb=np.asarray(Image.open(d/'images'/n).convert('RGB'))
  raw=detect(rgb,proc,gd,VOCAB,True,True)
  det=filtering(raw,.30)
  if experiment:
   old=detect(rgb,proc,gd,VOCAB[:3],False,True)+[q for q in raw if q['cid']>3]
   wood=detect(rgb,proc,gd,VOCAB[:3],True,False)+[q for q in raw if q['cid']>3]
   arms={}
   for key,src in [('orig',old),('ext',raw)]:
    for t in [.30,.45]:arms[key+str(t)]=filtering(src,t)
   arms.update(noTree=filtering(wood,.30),tree30=filtering(raw,.30,.30),noZoom=filtering([q for q in raw if not q['zoom']],.30))
   save(out.parent/'trials'/(Path(n).stem+'.json'),dict(name=n,arms=arms,candidates=[raw,old,wood]))
  with torch.inference_mode():
   pred.set_image(rgb.copy());cnt=Counter()
   for idx,q in enumerate(det):
    cnt[q['cid']]+=1
    q['cap5']=bool(cnt[q['cid']]<=5 or q['cid']==7)
    if not experiment and not q['cap5']:continue
    m,iou,_=pred.predict(box=np.asarray(q['box'],np.float32),multimask_output=False)
    a=m[0]>0
    if a.sum()<100:continue
    y,x=np.where(a);X,Y=int(x.min()),int(y.min());h=a[Y:y.max()+1,X:x.max()+1]
    q['mask']=dict(x=X,y=Y,w=h.shape[1],h=h.shape[0],q=float(iou[0]),px=int(h.sum()),data=np.packbits(h).tobytes().hex())
  target.parent.mkdir(exist_ok=True,parents=True)
  with open(str(target)+'.part','wb') as f:np.savez_compressed(f,dets=json.dumps(det),name=n,rgb_shape=rgb.shape,candidates=json.dumps(raw))
  os.replace(str(target)+'.part',target)
  print(s,n[-11:],len(det),sum('mask' in q for q in det),round(time.time()-ts,2),flush=True)
if __name__=='__main__':
 net='IDEA-Research/grounding-dino-base'
 proc=AutoProcessor.from_pretrained(net,local_files_only=True)
 gd=AutoModelForZeroShotObjectDetection.from_pretrained(net,local_files_only=True).cuda().eval()
 pred=SAM2ImagePredictor(build_sam2(SAM_CFG,SAM_CKPT,device="cuda"))
 for s in SITES:
  root=work(s);d,mp=mapping(s,root);t=load(root/'split.json')
  run(s,d,mp,root/'seg',t['dev']+t['extra'],proc,gd,pred,True)
