"""A physically independent raised light; replace (do not stack) the earlier region proxy."""
from core import *
from rtmodel import readmesh, FACETS, digest,stats_of_area
from collections import Counter
import sys

def process(s,out):
 src=Path('arch/out')/s/'patch.json';d=out/s;d.mkdir(parents=True,exist_ok=False);a=load(src);l=Path('private/curb2')/s/'patch.json';rt=Path('../integrated')/s/'rt';m=load(rt/'manifest.json');bank=np.memmap(rt/'faces.bin',dtype=FACETS,mode='r');by={r['id']:r for r in m['objects']}
 for x in a['extras']:x['mesh']=str((src.parent/x['mesh']).resolve())
 if l.is_file():
  med=load(l);lights={x['parent']:x for x in med['extras'] if x['kind']=='skylight'}
  for x in med['extras']:
   x['mesh']=str((l.parent/x['mesh']).resolve());e=x['evidence'];req(e['seated'] and e['agreement']>e['prior_agreement']and e['corners']<e['original'] and e['min_votes']>=2,'bad new light');x['rt_omit']=x['kind']=='mullion';e['rt']='raised ITU glass replaces welded aperture proxy; thin mullions display only';e['source_patch']=sha(l);e['revision']=sha(__file__)
  for k,x in lights.items():
   o=by[k];v,f=readmesh(rt/o['mesh']);t=bank[o['face_start']:o['face_start']+len(f)];areas=stats_of_area(v,f);role=t['role']==m['roles'].index('roof');old=[z for z in a['assignments'] if z['id']==k];mats=np.full(len(f),'',dtype='U24');n=np.zeros(len(f),'i4');names={}
   for p in old:
    ev=p['evidence'];ix=p['faces'];req(digest(f)==ev['tri_sha256'],'parent indices');mats[ix]=p['material'];n[ix]+=1;names[p['material']]=ev
   req(np.all(n==1),'coverage');vote=areas[(mats=='roof_metal')&role].sum()/areas[role].sum();req(vote>.8 and np.all(role[mats=='glass']),'ambiguous backing');a['assignments']=[z for z in a['assignments'] if z['id']!=k];mats[role]='roof_metal'
   for mat in sorted(set(mats)):
    take=np.where(mats==mat)[0];ev=names[mat].copy();ev.update(area_m2=float(areas[take].sum()),supersedes=sha(src),prior=names,backing_vote=float(vote),method='Area-dominant field covering complete roof; replace old aperture with depth-seated light. Other roles unmodified.',raised=x['id'],proposal=sha(l),source='inferred');a['assignments'].append(dict(id=k,material=str(mat),faces=take.tolist(),evidence=ev))
   print(s,k,round(vote,4),len(f),x['id'])
  a['extras'].extend(med['extras'])
 a['original_sha']=sha(src);a['producer']=sha(__file__);save(d/'patch.json',a)
if __name__=='__main__':
 for s in sites:process(s,Path(sys.argv[1]))
