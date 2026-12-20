"""Query a metric context window around each candidate in up to six input views."""
from common import *
import os,torch
from PIL import Image
os.environ.setdefault('HF_HOME',str(Path.home()/'.cache/huggingface'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
TEXT='passenger car . car . van . truck . bus . motor tricycle . motorcycle . dumpster . shipping container . solar panel . building roof . road marking .'
def infer(site,proc,model):
    root=base(site)/'v5-01p'
    rows=load(root/'views.json'); output=[]
    for j in range(0,len(rows),5):
        batch=rows[j:j+5]
        imgs=[Image.open(root/'cars'/r['file']).convert('RGB') for r in batch]
        inp=proc(images=imgs,text=[TEXT]*len(batch),return_tensors='pt',size={'shortest_edge':560,'longest_edge':560}).to('cuda')
        with torch.inference_mode():
            res=model(**inp)
        raw=proc.post_process_grounded_object_detection(res,input_ids=inp.input_ids,threshold=.21,text_threshold=.21,target_sizes=[(336,336)]*len(imgs))
        for r,t in zip(batch,raw):
            boxes=[dict(b=b.cpu().numpy(),score=float(v),label=l) for b,v,l in zip(t['boxes'],t['scores'],t['text_labels'])]
            output.append(dict(**r,boxes=boxes))
        if j%100==0:print(site,j,len(rows),flush=True)
    save(root/'near.json',dict(prompt=TEXT,data=output))
if __name__=='__main__':
    net='IDEA-Research/grounding-dino-base'
    proc=AutoProcessor.from_pretrained(net,local_files_only=True)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(net,local_files_only=True).cuda().eval()
    for site in SITES:infer(site,proc,model)
