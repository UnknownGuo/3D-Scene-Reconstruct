import os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['PIPE'])/'outdoor'))
from sfm import extract,load,save,sha,pc,require,fingerprint
start=time.monotonic();site=sys.argv[1];folder=Path(sys.argv[2]).resolve();base=Path(os.environ['PIPE'])/'outdoor/jobs'/site/'first'
source=load(base/'source.json');require(source['key']==site and source['digest']==fingerprint(source['files']),'tampered manifest')
folder.mkdir(parents=True,exist_ok=False);photo=folder/'photos';photo.mkdir();records=[]
for t in source['files']:
 if t['role']!='model':continue
 raw=Path(source['root'])/t['rel_path'];require(raw.resolve()==raw and raw.is_relative_to(source['root']) and Path(t['name']).name==t['name'],'unsafe raw path');require(raw.stat().st_size==t['bytes'] and sha(raw)==t['sha256'],'raw hash mismatch');(photo/t['name']).symlink_to(raw);records.append(t)
require(len(records)==source['counts']['model']and set(x.name for x in photo.iterdir())=={r['name'] for r in records},'modeling set')
save(folder/'source.json',source);m=extract(folder,source);q=load(folder/'models.json');q0=load(base/'models.json');require(q0['source']==q['source'],'source id');old=pc.Reconstruction(base/'sparse'/str(q0['index']));names=lambda v:{v.images[i].name for i in v.reg_image_ids()};x=names(m);y=names(old)
req=set(x['name'] for x in records);require(not(x-req)and not(y-req),'split');fp=load(folder/'features.json')['frames'];fp0=load(base/'features.json')['frames']
result=dict(site=site,source_sha=sha(base/'source.json'),code=sha(Path(os.environ['PIPE'])/'outdoor/sfm.py'),model=len(records),hashes=len(records),opened_check=len(set(p.name for p in photo.iterdir())-req),features_n=len(fp),changed_features=sum(fp[k]!=fp0.get(k)for k in fp),registered=len(x),lost=sorted(y-x),added=sorted(x-y),original=q0,current=q,elapsed_s=time.monotonic()-start,scope='raw registered model photos to CPU SfM; calibration, dense, downstream not certified')
save(folder/'proof.json',result);print(result,flush=True)
