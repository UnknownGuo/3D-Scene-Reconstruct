"""Local SAM3 segmentation, single producer, shared-device safeguards."""
import os,sys,hashlib,subprocess,json,time
from pathlib import Path


def budget(free,util,other):
    if other or util>8 or free<16896:return 0
    return min(7680,free-10240)


import io,tarfile,zlib,base64,platform,re
import numpy as np
from PIL import Image
BASE=Path(os.environ['FX_MODELS'])
PROMPTS=['street light pole','utility pole','metal fence','entrance gate','park bench','picnic table']
WEIGHT='6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a'


def sha(p):
    with open(p,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check(x,why):
    if not x:raise RuntimeError(why)


def snapshot():
    def smi(q):
        return subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits']).decode(errors='replace').strip()
    name,free,util=smi('gpu=name,memory.free,utilization.gpu').split(', ')
    check('5090' in name,'wrong device')
    other=[r for r in smi('compute-apps=pid,process_name').splitlines() if not r.startswith(str(os.getpid())+',') and re.search('python|vllm|blender|colmap|ollama|trtexec|llama|torch|nvidia-smi.exe|cuda',r,re.I)]
    return int(free),int(util),other


def producer_init():
    sys.path.insert(0,str(BASE/'sam3lib'))
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
    folder=BASE/'weights/sam3'
    check(sha(folder/'model.safetensors')==WEIGHT,'weights differ')
    import torch,transformers
    from transformers import Sam3Processor,Sam3Model
    torch.set_num_threads(2);torch.manual_seed(1);torch.backends.cudnn.benchmark=False
    samples=[]
    for _ in range(3):samples.append(snapshot());time.sleep(.45)
    cap=min(budget(*r) for r in samples)
    print('preflight',samples,'cap',cap,flush=True)
    check(cap>=6400,'busy; defer')
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    proc=Sam3Processor.from_pretrained(folder,local_files_only=True)
    m,info=Sam3Model.from_pretrained(folder,local_files_only=True,use_safetensors=True,output_loading_info=True)
    check(not any(info[k] for k in ('missing_keys','mismatched_keys','error_msgs') if k in info),'incomplete weights')
    m=m.eval().to('cuda')
    text=[proc(text=p,return_tensors='pt').to('cuda') for p in PROMPTS]
    meta=dict(prompts=PROMPTS,weights=WEIGHT,model='SAM3 local image segmentation',license='SAM License 2025-11-19',
              torch=torch.__version__,transformers=transformers.__version__,precision='bf16 autocast',code=sha(__file__),
              input_px=1008,threshold=.21,mask=.5,preflight=samples,limit_MiB=cap,device=torch.cuda.get_device_name())
    return torch,proc,m,text,meta


def predict(net,img):
    torch,proc,m,text,meta=net
    w,h=img.size
    # Native undistorted frame and overlapping high-resolution split crops.
    span=min(w,max(1008,int(.58*w)))
    tiles=[(0,0,w,h),(0,0,span,h),(w-span,0,w,h)]
    found=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for tid,(x,y,r,b) in enumerate(tiles):
            a=img.crop((x,y,r,b));inp=proc(images=a,return_tensors='pt').to('cuda')
            vis=m.get_vision_features(pixel_values=inp.pixel_values,return_dict=True)
            for k,tok in enumerate(text):
                pred=m(vision_embeds=vis,input_ids=tok.input_ids,attention_mask=tok.attention_mask)
                d=proc.post_process_instance_segmentation(pred,threshold=meta['threshold'],mask_threshold=.5,target_sizes=[(a.height,a.width)])[0]
                for j in d['scores'].argsort(descending=True)[:20].tolist():
                    box=d['boxes'][j].float().cpu().numpy()+[x,y,x,y]
                    mask=d['masks'][j].cpu().numpy()>0
                    jj,ii=np.where(mask)
                    if len(ii)<8:continue
                    i0,i1=int(ii.min()),int(ii.max())+1;j0,j1=int(jj.min()),int(jj.max())+1
                    packed=zlib.compress(np.packbits(mask[j0:j1,i0:i1]).tobytes(),3)
                    found.append(dict(k=k,tid=tid,box=box.tolist(),score=float(d['scores'][j]),pixels=len(ii),
                         bounds=[i0+x,j0+y,i1+x,j1+y],bits=base64.b64encode(packed).decode('ascii')))
    torch.cuda.synchronize()
    return tiles,found


def headroom(cuda_free,driver_free):
    free=min(cuda_free,driver_free)
    check(free>9216,'insufficient headroom')
    return free


def produce(name,out,limit=None,net=None):
    rec=json.loads(Path(name+'.receipt').read_bytes());path=Path(name+'.tar')
    check(sha(path)==rec['sha256'],'archive mismatch')
    if net is None:net=producer_init()
    torch,_,_,_,meta=net
    out.mkdir(exist_ok=True);target=out/(name+'.jsonl');stats=dict(meta,part=name,frames=0,crops=0,min_free_MiB=100000,input=rec)
    start=time.monotonic()
    with tarfile.open(path) as tar, target.with_suffix('.tmp').open('w',encoding='utf8') as stream:
        rows=json.load(tar.extractfile(name+'.json'))
        check(len(rows)==rec['frames'] and len({r['key'] for r in rows})==len(rows),'frame mismatch')
        for n,r in enumerate(rows[:limit]):
            check(r['role']=='modeling' and Path(r['key']).name==r['key'],'role')
            raw=tar.extractfile(r['key']).read();check(hashlib.sha256(raw).hexdigest()==r['input_sha'],'bad image')
            img=Image.open(io.BytesIO(raw)).convert('RGB');check(list(img.size[::-1])==r['shape'],'shape')
            def guard():
                free=headroom(torch.cuda.mem_get_info()[0]//2**20,int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'])))
                stats['min_free_MiB']=min(stats['min_free_MiB'],free)
                check(free>9216,'headroom pause')
            guard()
            if n and n%32==0:
                time.sleep(1.15);s=snapshot();print('idle probe',s,flush=True)
                check(not s[2] and s[0]>9216 and s[1]<15,'competition pause')
            tiles,masks=predict(net,img);guard()
            stream.write(json.dumps(dict(r,instances=masks,tiles=tiles),allow_nan=False)+'\n')
            stats['frames']+=1;stats['crops']+=len(tiles)
            stats['peak_reserved_MiB']=torch.cuda.max_memory_reserved()/2**20
            if n%8==0 or limit:
                stream.flush();print(name,n+1,len(masks),round(time.monotonic()-start,2),stats['peak_reserved_MiB'],stats['min_free_MiB'],flush=True)
    target.with_suffix('.tmp').replace(target)
    stats.update(sha256=sha(target),seconds=time.monotonic()-start)
    receipt=target.with_suffix('.ok');receipt.with_suffix('.new').write_text(json.dumps(stats,indent=2));receipt.with_suffix('.new').replace(receipt)
    return stats


from contextlib import contextmanager
@contextmanager
def exclusive(path):
    with path.open('x') as lock:lock.write(str(os.getpid()))
    try:yield
    finally:path.unlink()

if __name__=='__main__':
    with exclusive(Path('device.lock')):
        net=producer_init()
        for part in sys.argv[1:]:
            check(re.fullmatch('part[0-9]+',part) and not (Path('pred')/(part+'.ok')).exists(),'invalid or already completed batch')
            print(json.dumps(produce(part,Path('pred'),net=net)),flush=True)
