"""Distinguish actual transport changes from JSON, provenance and sub-float32 changes."""
from base import *
import sys
from collections import Counter
from mesh import vol
def measure(name):
 root=E/'runs'/name
 assert root.parent==E/'runs'
 cfg=load(root/'run.json')
 prior=P/cfg['compare'];new=root/'out'
 qout={};tally=Counter();peak=0.;retired=[];added=[]
 for s in SITES:
  earlier=load(prior/s/'ready.json');recent=load(new/s/'ready.json')
  old={x['id']:x for x in earlier['objects']};current={x['id']:x for x in recent['objects']}
  assert set(old)==set(current)
  details={};kinds=Counter()
  for k,b in current.items():
   a=old[k]
   assert a['kind']==b['kind']
   if a['sha256']==b['sha256']:
    kinds['byte_equal']+=1;continue
   p=prior/s/(k+'.npz');f=new/s/(k+'.npz')
   assert a['sha256']==sha(p) and b['sha256']==sha(f)
   u=exchange.read(p,True);v=exchange.read(f,True)
   assert u['prototype']==v['prototype']and u['kind']==v['kind']
   same_indices=np.array_equal(u['f'],v['f'])
   same_sig=all(np.array_equal(u[x],v[x])for x in ('groups','mat','evidence'))
   same_basis=all(np.array_equal(u[x].astype('f'),v[x].astype('f'))for x in ('transform','v'))
   metric_equal=same_indices and same_basis and same_sig
   exact=all(np.array_equal(u[x],v[x])for x in ('transform','v'))
   case='header_only' if metric_equal and exact else 'below_export_precision'if metric_equal else 'transport_changed'
   kinds[case]+=1
   delta=float(np.max(np.linalg.norm(v['v']-u['v'],axis=1)))if same_indices and u['v'].shape==v['v'].shape else None
   if delta is not None:peak=max(peak,delta)
   m0=vol(u['v'][u['f']]);m1=vol(v['v'][v['f']])
   q0=u['meta'].get('dual_crop',{});q1=v['meta'].get('dual_crop',{})
   if bool(q0)!=bool(q1):(added if q1 else retired).append(s+'/'+k)
   details[k]=dict(kind=u['kind'],reason=case,same_indices=same_indices,same_face_codes=same_sig,
     same_float32_vertices_and_transform=same_basis,max_index_displacement_m=delta,volume_difference_m3=m1-m0,
     previous_clipping=q0.get('replacements'),current_clipping=q1.get('replacements'))
  qout[s]=dict(counts=kinds,changed=details)
  tally.update(kinds)
 result=dict(counts=tally,peak_same_index_displacement_m=peak,clipping_removed=retired,clipping_added=added,
            previous=str(prior.relative_to(P)),new=str(new.relative_to(P)),sites=qout)
 filename=E/'qa'/('transport_'+name+'.json')
 if filename.exists():assert load(filename)==json.loads(json.dumps(result,default=exchange.default))
 else:dump(filename,result)
 print(tally,'max comparable vertex',peak,'clip new',added,'retired',retired)
if __name__=='__main__':measure(sys.argv[1])
