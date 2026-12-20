"""Exact replay of legacy frame detector without top-k truncation. Keep instances independently."""
from clockwork import *
import importlib.util,sys,time
from collections import Counter
import torch
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
from transformers.utils import cached_file
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
def start(sam=True):
    r=get(M/'seg_rest/run_meta.json');g=M/'src/pipeline/gate3_segment.py'
    sig=r['inference_signature']
    if sha(g)!=sig['code'] or r['config_sha256']!=meta['config_sha256']:raise ValueError('wrong inference source')
    spec=importlib.util.spec_from_file_location('baseline_detector',g);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.torch=torch
    if (m.TABLE.digest!=r['vocab_sha256'] or [m.TXT_TH,m.CHUNK,m.IMG_SIZE,m.N_TILES,m.TILE_FRAC,m.TILE_SIZE,m.FULL_IMAGE,m.FINE_CROP,m.MAX_PER_CLASS,m.MAX_BOXES,m.DTYPE]!=sig['settings']):raise RuntimeError('settings')
    net='IDEA-Research/grounding-dino-base'
    assert sha(cached_file(net,'model.safetensors',local_files_only=True))==sig['gdino']
    proc=AutoProcessor.from_pretrained(net,local_files_only=True)
    gd=AutoModelForZeroShotObjectDetection.from_pretrained(net,local_files_only=True).to('cuda').eval()
    pred=None
    if sam:
        assert sha(m.PROJECT['sam2_ckpt'])==sig['sam2']
        pred=SAM2ImagePredictor(build_sam2(sig['sam2_cfg'],m.PROJECT['sam2_ckpt'],device='cuda'))
    return m,proc,gd,pred
def encode(pred,b,imgshape):
    mk,q,_=pred.predict(box=np.array(b,dtype=np.float32),multimask_output=False)
    a=mk[0]>0; yy,xx=np.nonzero(a)
    if not len(xx):return None
    x,y=int(xx.min()),int(yy.min())
    z=a[y:yy.max()+1,x:xx.max()+1];return dict(x=x,y=y,w=z.shape[1],h=z.shape[0],q=float(q[0]),pixels=int(z.sum()),data=np.packbits(z.ravel()).tobytes().hex())
def uncapped(gi,im,m,proc,gd,pred):
    old=get(path(gi))
    assert old['model_wh']==[2048,1365]
    small=cv2.resize(im,tuple(old['model_wh']),interpolation=cv2.INTER_AREA)
    m.MAX_PER_CLASS=m.MAX_BOXES=sys.maxsize
    b,l,sc=m.detect_frame(small,proc,gd,True)
    labels=[m.ID2LABEL[int(c)] for c in l]
    # Original cap applied after NMS. Replay exactly on the same candidate set.
    kept=[];cnt=Counter()
    for j,k in enumerate(labels):
        if cnt[k]<15 and len(kept)<100:kept.append(j);cnt[k]+=1
    bb=[[round(float(v),2) for v in b[j]] for j in kept]
    same=bb==old['box_xyxy'] and [labels[j] for j in kept]==old['box_labels']
    det=[]
    if 'vehicle' in labels:pred.set_image(small)
    for j,k in enumerate(labels):
        d=dict(box=b[j],label=k,score=float(sc[j]),capped=j in kept)
        if k=='vehicle':d['mask']=encode(pred,b[j],small.shape)
        det.append(d)
    return dict(gi=gi,replay=same,original=old['boxes'],origcars=old['box_labels'].count('vehicle'),n=len(labels),cars=labels.count('vehicle'),det=det,source=old['source_sha256'],config=old['config_sha256'])
def replay():
    plan=get(V/'pilot/plan.json')
    assert plan['index']==sha(source/'index.json')
    todo=list(dict.fromkeys(sum([plan['frames'][key] for key in ['edge','park','time','lake','awning','deck','other']],[])))
    m,proc,gd,pred=start()
    for gi in todo:
        f=V/'pilot/uncapped'/f'{gi}.json'
        if f.exists() and get(f)['source']==receipt(gi)['source_sha256']:continue
        t=time.time();r=uncapped(gi,rgb(gi),m,proc,gd,pred);r.update(elapsed=time.time()-t,mb=int(torch.cuda.max_memory_allocated()/2**20))
        dump(f,r);print(gi,r['replay'],r['origcars'],r['cars'],round(r['elapsed'],2),r['mb'],flush=True)
if __name__=='__main__':replay()
