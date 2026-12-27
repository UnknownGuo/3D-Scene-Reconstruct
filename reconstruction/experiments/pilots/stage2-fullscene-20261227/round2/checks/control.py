from core import *
from rtmodel import FACETS
from radio import build
import sys
site,out=sys.argv[1:3];src=Path('../candidate_v2')/site/'rt';m=load(src/'manifest.json');tags=np.memmap(src/'faces.bin',dtype=FACETS,mode='r');refs=load(Path('../buildings/materials_v2')/site/'receipt.json');assign=[]
for x in refs['rows']:
 if x['status']!='evidence_backed_candidate':continue
 o=next(ob for ob in m['objects']if ob['id']==x['id']);a=tags[o['face_start']:o['face_start']+o['faces']];g=a['group']*256+a['role'];select=np.isin(g,np.unique(g[x['face_indices']]))
 assign.append(dict(id=x['id'],faces=np.flatnonzero(select).tolist(),material=x['material'],evidence='ENGINEERING CONTROL ONLY: expand first-round selected region groups; not a material verdict'))
f=Path(out)/site;f.mkdir(parents=True,exist_ok=False);save(f/'control.json',dict(site=site,assignments=assign));build(src,f/'rt',[f/'control.json'],True)
