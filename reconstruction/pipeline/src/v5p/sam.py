"""SAM 2 regional water proposals from locked, registered modeling views."""
import t07_semantics as t
from common import *
import torch
from PIL import Image
from collections import defaultdict
def main(s,model):
    root=base(s)/'v5-01p'
    cfg=load(root/'prompts.json');folder=Path(cfg['dir'])
    d,mp=mapping(s,work(s));check(folder==d/'images' and set(cfg['verified'])==set(mp),'model binding')
    grouped=defaultdict(list)
    for row in cfg['prompts']:grouped[row['name']].append(row)
    values={};stats=[]
    with torch.inference_mode():
        for n,rows in grouped.items():
            assert n in mp and sha(folder/n)==cfg['verified'][n]
            image=np.array(Image.open(folder/n).convert('RGB'))
            model.set_image(image)
            for r in rows:
                xy=np.array(r['clicks'],np.float32)
                for method in ['points','box','both']:
                    opts={}
                    if method!='box':opts.update(point_coords=xy,point_labels=np.ones(len(xy),np.int32))
                    if method!='points':opts.update(box=np.array(r['box'],np.float32))
                    mask,score,_=model.predict(**opts,multimask_output=False)
                    v=mask[0]>0
                    key=method+'_'+str(r['k'])+'_'+str(r['j'])
                    values[key]=np.packbits(v)
                    stats.append(dict(key=key,n=int(v.sum()),quality=float(score[0])))
    np.savez_compressed(root/'water_votes.npz',**values)
    save(root/'sam.json',dict(s=s,records=stats,config=sha(root/'prompts.json')))
    print(s,len(grouped),len(stats),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    model=t.SAM2ImagePredictor(t.build_sam2(t.SAM_CFG,t.SAM_CKPT,device='cuda'))
    for s in ['b_block','village_farm','reservoir']:main(s,model)
