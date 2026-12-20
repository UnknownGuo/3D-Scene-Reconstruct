"""Private, offline visual corroboration. Scores are for triage, not calibrated probabilities."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from transformers import ChineseCLIPProcessor,ChineseCLIPModel,ChineseCLIPConfig
import torch,json
from pathlib import Path
from PIL import Image
from common import *
bank=dict(passenger='一辆停放的轿车',suv='一辆汽车的俯视照片',van='面包车或小货车',truck='卡车或工程车',cycle='一辆三轮车或电动车',street='空的道路和人行道',plant='绿化带和树木',roof='房屋屋顶',utility='电线杆和变压器',bin='建筑工地上的集装箱或垃圾箱',roadmark='空的停车位和白色标线')
def infer(processor,model,s):
    root=base(s)/'v5-01p'
    rows=load(root/'views.json');data=[]
    for j in range(0,len(rows),24):
        batch=rows[j:j+24]
        imgs=[Image.open(root/'cars'/r['file']).convert('RGB') for r in batch]
        t=processor(text=list(bank.values()),images=imgs,return_tensors='pt',padding=True)
        t={k:x.to('cuda') for k,x in t.items()}
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            res=model(**t)
        logits=res.logits_per_image.float().cpu().numpy()
        for row,values in zip(batch,logits):data.append(dict(**row,score=values))
    save(root/'clip.json',dict(terms=bank,data=data))
    print(s,len(data),flush=True)
if __name__=='__main__':
    path=next((Path(os.environ.get('HF_HOME',Path.home()/'.cache/huggingface'))/'hub/models--OFA-Sys--chinese-clip-vit-large-patch14-336px/snapshots').glob('*/pytorch_model.bin')).parent
    processor=ChineseCLIPProcessor.from_pretrained(path,local_files_only=True)
    cfg=ChineseCLIPConfig.from_pretrained(path,local_files_only=True)
    model=ChineseCLIPModel(cfg)
    state=torch.load(path/'pytorch_model.bin',map_location='cpu',weights_only=True)
    res=model.load_state_dict(state,strict=False)
    print('key check',res,flush=True)
    assert not res.missing_keys and all('position_ids' in k for k in res.unexpected_keys)
    model.cuda().eval()
    for s in SITES:infer(processor,model,s)
