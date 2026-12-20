"""Check coarse body families in existing train views. Never use score as a calibrated probability."""
from clockwork import *
from PIL import Image
import sys,time
from collections import defaultdict,Counter
# families used to flag missing prototypes, not to determine coordinates
families={
    'passenger':['轿车','SUV小汽车','小型家用汽车','小轿车'],
    'van':['白色面包车','商务面包车','厢式客货两用面包车','中型客车'],
    'tractor':['没有挂车的半挂车车头','牵引车头','没有车厢的卡车头','半挂牵引车'],
    'box':['集装箱货车','厢式货车','封闭式卡车','有车厢的大货车'],
    'flat':['空车斗的平板货车','敞开车厢的货车','小型平板卡车','空载卡车'],
    'machine':['正在施工的挖掘机','挖土机','履带式挖掘机','工程机械'],
    'stand':['路边小吃摊车','流动餐车','街头售货车','可移动的小商亭'],
    'narrow':['电动三轮车','摩托车','自行车','小型三轮车']}
def near(q,num):
    mid=np.r_[q['xy'],q['z']+.60*q['size'][2]]
    best=[]
    for gi in q['support_ids']:
        a=cams[str(gi)];uv,z=proj(mid[None],a);x,y=uv[0];z=z[0]
        if not np.isfinite(x) or z<=0:continue
        w=max(2.25,.64*q['size'][0])*a['K'][0][0]/z
        margin=min(x,y,a['w']-x,a['h']-y)
        if margin < w*.70:continue
        r=(mid-a['C'])/np.linalg.norm(mid-a['C'])
        merit=min(1,w/160)+.35*np.sqrt(abs(r[2]))+min(margin/w,1)*.20
        best.append((merit,gi,r,x,y,w))
    take=[]
    while best and len(take)<num:
        j=np.argmax([a+(min(np.linalg.norm(r-t[2]) for t in take)*.62 if take else 0) for a,_,r,*_ in best])
        take.append(best.pop(j))
    return [(gi,x,y,w) for _,gi,r,x,y,w in take]
def run(stage):
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor
    started=time.time()
    dest=V/'area'/'vehicle_profiles';dest.mkdir(exist_ok=True)
    root=Path(os.environ['HF_HOME'])/'hub/models--OFA-Sys--chinese-clip-vit-large-patch14-336px/snapshots'
    model=dest/'config';model.mkdir(exist_ok=True)
    manifest={}
    for file in ('config.json','preprocessor_config.json','vocab.txt','model.safetensors'):
        f=next(root.glob('*/'+file))
        t=model/file
        if not t.exists():t.symlink_to(f)
        assert t.resolve()==f.resolve()
        manifest[file]=sha(t)
    device='cuda'
    proc=ChineseCLIPProcessor.from_pretrained(model,local_files_only=True,use_fast=False)
    net=ChineseCLIPModel.from_pretrained(model,local_files_only=True,use_safetensors=True).eval().to(device)
    user=[f'照片中有一辆{term}' for title in families for term in families[title]]
    with torch.inference_mode():
        tex=net.text_projection(net.text_model(**proc(text=user,padding=True,return_tensors='pt').to(device))[0][:,0,:])
        tex=tex/tex.norm(dim=1,keepdim=True)
        tex=tex.reshape(len(families),-1,tex.shape[-1]).mean(1)
        tex=tex/tex.norm(dim=1,keepdim=True)
    rows=get(V/'review/roadB/vehicles.json')
    if stage=='pilot':rows=[q for i,q in enumerate(rows) if q['kind'] in ['flatbed','pickup','box_truck','bus'] or i%37==0]
    requests=defaultdict(list);output={q['id']:dict(k=q['kind'],sources=[]) for q in rows}
    for q in rows:
        for gi,x,y,w in near(q,4 if q['size'][0]>5 or q.get('proxy_kind') else 3):
            requests[gi].append((q['id'],x,y,w))
    def flush(buf):
        if not buf:return
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            X=net.get_image_features(**proc(images=[r[2]for r in buf],return_tensors='pt').to(device))
        X=X.float()
        scores=100*(X/X.norm(dim=1,keepdim=True))@tex.T
        for (key,gi,_),score in zip(buf,scores.cpu().numpy()):
            output[key]['sources'].append(dict(gi=gi,v=score))
        buf.clear()
    buf=[]
    print('proposals',len(rows),'frames',len(requests))
    for gi,items in requests.items():
        img=Image.fromarray(rgb(gi))
        for key,x,y,w in items:
            crop=img.crop((x-w,y-w,x+w,y+w)).resize((336,336),Image.Resampling.LANCZOS)
            buf.append((key,gi,crop))
            if len(buf)>=10:flush(buf)
    flush(buf)
    names=list(families)
    for key,q in output.items():
        if not q['sources']:continue
        mat=np.vstack([r['v']for r in q['sources']])
        rank=np.argsort(-mat.mean(0));a,b=rank[:2]
        q.update(best=names[a],agree=int((mat.argmax(1)==a).sum()),runner=names[b],margin=float(mat[:,a].mean()-mat[:,b].mean()))
        if stage=='pilot' or q['best'] not in ['passenger','van']:print(key,q['k'],q['best'],q['agree'],len(mat),round(q['margin'],1),q['runner'])
    dump(dest/(stage+'.json'),dict(names=names,models=manifest,tasks=len(requests),elapsed=time.time()-started,inputs=sha(V/'review/roadB/vehicles.json'),code=sha(__file__),rows=output))
    print('done',round(time.time()-started,2),torch.cuda.max_memory_allocated()//1048576,Counter(q.get('best','n/a')for q in output.values()))
if __name__=='__main__':run(sys.argv[1])
