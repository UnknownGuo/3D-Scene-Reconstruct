"""T07, auxiliary probability maps. Store model-resolution distributions."""
from common import *
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation
WEIGHTS=P/'assets/ade'
LABELS=[['building','house','skyscraper'],['road','sidewalk','earth floor','path','runway'],['tree','palm','plant'],['grass','field'],['earth','sand'],['river','lake','water','swimming pool','sea'],['car','bus','truck','van']]
def probs(logits,groups):
 p=logits.float().softmax(1)
 return torch.stack([p[:,g].sum(1) for g in groups],1)
def main(sites,batch):
 check(sha(WEIGHTS/'model.safetensors')=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9','ADE weights')
 net=SegformerForSemanticSegmentation.from_pretrained(WEIGHTS,local_files_only=True).cuda().eval()
 ids=[[i for i,c in net.config.id2label.items() if c in label] for label in LABELS]
 check(all(ids),'missing ADE label')
 pre=load(WEIGHTS/'preprocessor_config.json');mu=np.array(pre['image_mean'],'f');std=np.array(pre['image_std'],'f')
 for s in sites:
  t=time.time();r=work(s,batch);d,mp=mapping(s,r);out=r/'aux';out.mkdir(exist_ok=True)
  allow=load(r/'dev_input.json')['dense'] if batch=='rc5-dev' else load(r/'dense_input.json')['dense']
  names=list(mp);stats=[]
  for i in range(0,len(names),6):
   frames=names[i:i+6];xs=[]
   for n in frames:
    p=d/'images'/n;check(allow[n]==sha(p),'unbound input')
    with Image.open(p) as img:xs.append((np.asarray(img.convert('RGB').resize((512,512),Image.Resampling.BILINEAR),'f')/255.-mu)/std)
   with torch.inference_mode():
    logits=net(torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda()).logits
    pr=probs(logits,ids);check(torch.isfinite(pr).all() and pr.sum(1).max()<1.0001,'probability bounds')
    a=pr.mul(255).round().byte().cpu().numpy()
   for n,v in zip(frames,a):
    np.savez_compressed(out/(Path(n).stem+'.npz'),p=v,pw=v[5],pv=v[6],input_sha=allow[n])
    stats.append((v.max((1,2)),(v>=140).sum((1,2))))
  result=dict(site=s,n=len(names),groups=ids,maxima=np.max([x[0] for x in stats],0),frames_ge140=np.sum([x[0]>=140 for x in stats],0),pixels_ge140=np.sum([x[1] for x in stats],0),seconds=time.time()-t,peakMB=torch.cuda.max_memory_allocated()/2**20)
  save(out/'report.json',result);print(result,flush=True)
if __name__=='__main__':main(SITES if len(sys.argv)<2 else [sys.argv[1]],sys.argv[2] if len(sys.argv)>2 else 'rc5-dev')
