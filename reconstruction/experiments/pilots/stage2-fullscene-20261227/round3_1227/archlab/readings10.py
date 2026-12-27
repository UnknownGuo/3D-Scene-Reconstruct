from core import *
from pathlib import Path
import numpy as np
from PIL import Image
X=Path(__file__).resolve().parents[1];A=X/'review10';v=X/'archlab/evidence/votes.json';initial=load(X/'archlab/triage.json');m=load(X/'private/facades/manifest.json');rows=load(v);p=X/'private/facades';look={};out=[];registry={}
for i in range(2):
 img=A/('tile7_%d.png'%i);assert initial['boards'][i]==sha(img);board=np.asarray(Image.open(img));assert board.shape[0]%372==0 and board.shape[1]==1410
 for j in range(board.shape[0]//372):
  y=372*j+22;c=[board[y:y+350,x:x+700,:] for x in (0,710)];look[tuple(hashlib.sha256(a.tobytes()).hexdigest()for a in c)]=[i,j]
assert len(look)==len(rows)==7
for k,z in rows.items():
 g=m[k];pairs=g['pairs'];photos=[p/t['file']for t in pairs];hashes=list(map(sha,photos));assert hashes==z['photos']==[a['sha']for a in pairs];pick=tuple(hashlib.sha256(np.asarray(Image.open(a)).tobytes()).hexdigest()for a in photos);i,j=look.pop(pick);key=hashlib.sha256(json.dumps([initial['boards'][i],j,k,*hashes],separators=(',',':')).encode()).hexdigest();assert initial['readings'][hashes[0]]==z['reading'];registry[key]=z['reading'];out.append(dict(key=key,board=i,row=j,person=k,hashes=hashes,choice=z['reading'],use=z['use']))
assert not look
def resolve(t,paths):
 h=[sha(a)for a in paths];i=t['board'];return registry[hashlib.sha256(json.dumps([initial['boards'][i],t['row'],t['person'],*h],separators=(',',':')).encode()).hexdigest()]
assert len(registry)==7
for k,z in enumerate(out):
 f=[p/a['file']for a in m[z['person']]['pairs']];other=[p/a['file']for a in m[out[k-1]['person']]['pairs']];assert resolve(z,f)==z['choice']
 for n in range(2):
  wrong=f.copy();wrong[n]=other[n]
  try:resolve(z,wrong)
  except KeyError:continue
  raise AssertionError('one-sided triage')
save(A/'paired_readings.json',dict(input=sha(v),registry=registry,rows=out,first_swap_rejected=True,second_swap_rejected=True,used=sum(x['use']for x in out),original=sha(X/'archlab/triage.json'),script=sha(__file__),scope='Post-hoc crosswalk. Both original image pairs exactly occupy one row in reviewed PNG; cannot prove human attention. No new votes.'))
print('JOINT',len(out),len(registry),sum(t['use']for t in out))
