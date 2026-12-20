"""New modelling-only derived masks. Preserve detector revision; remove per-category caps."""
import t07_semantics as t
from common import *
from PIL import Image
import torch
t.MAX_BOXES=t.MAX_PER_CLASS=float('inf')
net='IDEA-Research/grounding-dino-base'
proc=t.AutoProcessor.from_pretrained(net,local_files_only=True)
gd=t.AutoModelForZeroShotObjectDetection.from_pretrained(net,local_files_only=True).cuda().eval()
sam=t.SAM2ImagePredictor(t.build_sam2(t.SAM_CFG,t.SAM_CKPT,device='cuda'))
for s in ['b_block','village_farm','reservoir']:
 root=work(s);d,mp=mapping(s,root);approved=load(root/'dev_input.json')['dense'];check(set(approved)==set(mp),'bound inputs')
 out=base(s)/'v5-01/seg';out.mkdir(exist_ok=True)
 for j,n in enumerate(sorted(mp)):
  img=d/'images'/n;check(sha(img)==approved[n],'unverified modeling frame')
  file=Path(n).stem+'.npz';dest=out/file
  if dest.exists():
   check(str(np.load(dest)['input_sha'])==approved[n],'cache');continue
  rgb=np.array(Image.open(img).convert('RGB'));pre=root/'seg'/file
  if pre.exists():
   v=np.load(pre);check(str(v['name'])==n,'wrong frame');raw=json.loads(str(v['candidates']))
  else:raw=t.detect(rgb,proc,gd,t.VOCAB,True,True)
  det=t.filtering(raw,.30);cnt=Counter()
  with torch.inference_mode():
   sam.set_image(rgb)
   for q in det:
    k=q['cid'];cnt[k]+=1;q['cap5']=cnt[k]<=5 or k==7
    m,iou,_=sam.predict(box=np.asarray(q['box'],np.float32),multimask_output=False)
    a=m[0]>0
    if a.sum()<100:continue
    y,x=np.where(a);X,Y=int(x.min()),int(y.min());h=a[Y:y.max()+1,X:x.max()+1]
    q['mask']=dict(x=X,y=Y,w=h.shape[1],h=h.shape[0],q=float(iou[0]),px=int(h.sum()),data=np.packbits(h).tobytes().hex())
  with open(str(dest)+'.part','wb') as f:np.savez_compressed(f,dets=json.dumps(det),name=n,rgb_shape=rgb.shape,candidates=json.dumps(raw),input_sha=approved[n])
  os.replace(str(dest)+'.part',dest);print(now(),s,j+1,len(det),cnt[7],flush=True)
