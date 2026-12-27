from core import *
from rtmodel import frequency_params
import shutil,sys
from collections import Counter

def build(s):
 root=Path('bridge_5b')/s;src=Path('assembled_d5')/s;v=src/'rt';w=src/'welded/rt';h=load(Path('review/ct5',s,'bound.json'));a=load(v/'manifest.json');b=load(w/'manifest.json');lib=load(v/'materials.json');parts={x['id']:x for x in a['objects']};par={x['id']:x for x in b['objects']};mapping=v/'topology/split_membership.npz';req(sha(mapping)==a['split_membership_sha256'],'map drift');req(h['plan']==sha(src/'eaves/plan.json')and h['hashes']['radio']['manifest.json']==sha(v/'manifest.json')and h['hashes']['welded']['manifest.json']==sha(w/'manifest.json'),'binding');req(not root.exists(),'not empty');root.mkdir(parents=True);shutil.copytree(w,root/'rt',ignore=shutil.ignore_patterns('__pycache__'));(root/'tables').mkdir();shutil.copy2('review/portable_itu.py',root/'load_itu.py');shutil.copy2(mapping,root/'tables/split_membership.npz');shutil.copy2(v/'materials.json',root/'tables/materials.json');shutil.copy2(v/'manifest.json',root/'tables/split.json');tables={}
 with np.load(mapping)as loc:
  for key,q in a['split_entities'].items():
   require=par[key];req(a['entities'][key]['source_welded_triangles']==require['tri_sha256'],'face drift');arr=np.full((require['faces'],5),np.nan,dtype='<f4');counts=Counter()
   for j in q['shape_ids']:
    f=loc[j+'_face'];req(np.all((f>=0)&(f<len(arr)))and np.isnan(arr[f]).all() and len(np.unique(f))==len(f),'overlap');material=parts[j]['material'];m=frequency_params(lib,material,3500000000);arr[f]=[m[t] for t in ['relative_permittivity','conductivity','thickness','scattering_coefficient','xpd_coefficient']];counts[material]+=len(f)
   req(np.isfinite(arr).all()and counts==q['materials'],'incomplete');np.save(root/'tables'/(key+'.npy'),arr,allow_pickle=False);tables[key]=dict(table=hashlib.sha256(arr.tobytes()).hexdigest(),counts=counts)
 req(tables==h['materials'],'wrong material values');files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*'))if p.is_file()};save(root/'binding.json',dict(site=s,tables=tables,files=files,split=sha(v/'manifest.json'),parent=sha(w/'manifest.json'),blend=sha(src/'model.blend'),seed_plan=h['plan'],loader=sha(root/'load_itu.py'),builder=sha(__file__),hz=3500000000,seeds=[42,73],edge_diffraction=True));(root/'reports').mkdir();print(s,len(tables),len(files))
if __name__=='__main__':
 for s in sys.argv[1:]:build(s)
