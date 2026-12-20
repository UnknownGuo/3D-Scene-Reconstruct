"""Dense pixel baseline for development. Local inference. Do not redistribute third-party weights."""
from clockwork import *
import sys,time,torch
from transformers import SegformerForSemanticSegmentation
from PIL import Image
import torch.nn.functional as F
def run(stage,device):
    md=V/'models/ade'
    assert sha(md/'model.safetensors')=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'
    m=SegformerForSemanticSegmentation.from_pretrained(md,local_files_only=True,use_safetensors=True).eval().to(device)
    if stage=='pilot':
        q=get(V/'pilot/plan.json')['frames']
        ids=list(dict.fromkeys(q['lake']+q['other']+q['deck']+q['park']+q['edge'][-5:]))
        ts=get(V/'pilot/tiles.json')
        ids+=sorted({v['gi'] for r in ts if r['water']>0 for v in r['views']}-set(ids))
    else:
        ids=get(V/stage/'dense_frames.json')
    ids=list(dict.fromkeys(ids));rdir=V/'cache/dense'
    rdir.mkdir(exist_ok=True,parents=True)
    water=[i for i,c in m.config.id2label.items() if c in ['water','sea','river','lake','swimming pool']]
    car=[i for i,c in m.config.id2label.items() if c in ['car','bus','truck','van']]
    assert set(water)=={21,26,60,109,128}
    cfg=get(md/'preprocessor_config.json')
    mean=np.array(cfg['image_mean'],'f');std=np.array(cfg['image_std'],'f')
    for i,gi in enumerate(ids):
        p=rdir/f'{gi}.npz';r=receipt(gi)
        if p.exists():
            with np.load(p) as z:
                assert str(z['src'])==r['source_sha256'] and str(z['weights'])==sha(md/'model.safetensors')
            continue
        t=time.time()
        im=Image.fromarray(rgb(gi)).resize((512,512),resample=Image.Resampling.BILINEAR)
        mat=((np.asarray(im).astype('f')/255)-mean)/std
        x=torch.from_numpy(mat.transpose(2,0,1)).unsqueeze(0).to(device)
        with torch.inference_mode():
            y=m(pixel_values=x).logits[0]
            yy=F.interpolate(y.unsqueeze(0),size=(341,512),mode='bilinear',align_corners=False)[0]
            q=yy.softmax(0);best=yy.argmax(0)
        pred=best.cpu().numpy().astype('u1')
        pw=np.round(q[water].sum(0).cpu().numpy()*255).astype('u1')
        pc=np.round(q[car].sum(0).cpu().numpy()*255).astype('u1')
        with open(p.with_suffix('.part'),'wb') as fp:
            np.savez_compressed(fp,pred=pred,water=pw,vehicle=pc,src=r['source_sha256'],weights=sha(md/'model.safetensors'))
        p.with_suffix('.part').replace(p)
        print(gi,round((pw>127).mean(),3),round((pc>127).mean(),3),round(time.time()-t,2),flush=True)
    dump(V/stage/'dense_done.json',ids)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
