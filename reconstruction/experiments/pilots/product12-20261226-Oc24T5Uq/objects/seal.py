"""Record content digests binding every geometry component to the selected input snapshots.
Self-contained integrity ledger, not a third-party digital signature.
"""
from base import *
import sys
from recheck import inventory,merge
def validate(job):
 root=E/'runs'/job
 assert root.parent==E/'runs'
 x=load(root/'run.json');assert x['passed']and x['complete']and sorted(x['requested_sites'])==sorted(SITES)
 assert x['mode']=='build'
 terra=P/x['terrain'];context=P/x['buildings'];extra=P/x['overlay']
 stage1=load(root/'qa/cross/settled/summary.json');stage2=load(root/'qa/cross/lod22/summary.json')
 assert stage1['clear']and stage2['clear']and not stage1['errors'] and not stage2['errors']
 info={};bound=set()
 for s in SITES:
  receipts=x['inputs'][s]
  t=terra/s/'Terrain.npz';sample=terra.parent/'sample'/(s+'.npz')
  assert sha(t)==receipts['terrain']==load(t.parent/'ready.json')['sha256']and sha(sample)==receipts['sample']
  a,sa=inventory(context,s,True);b,sb=inventory(extra,s,True);c,sc=inventory(root/'out',s,True)
  assert sa==receipts['context']and sb==receipts['overlay']
  assert all(load(path/s/'ready.json')['terrain_sha']==receipts['terrain']for path in (context,extra,root/'out'))
  assert load(root/'out'/s/'ready.json')['library_sha']==sha(root/'library/manifest.json')
  target=load(root/'qa/cross/lod22'/(s+'.json'))
  base=load(root/'qa/cross/settled'/(s+'.json'))
  assert target['source_base']==base['source_base']==sa and target['source_objects']==base['source_objects']==sc and target['source_replacement']==sb
  assert not (base['hits']or target['hits'])
  assert len(merge(a,b))==len(a)
  info[s]=dict(terrain=sha(t),sample=sha(sample),base=sa,lod22=sb,objects=sc,n_base=len(a),n_lod22=len(b),n_objects=len(c))
  bound.update([t,sample,t.parent/'ready.json',context/s/'ready.json',extra/s/'ready.json',
        P/x['placement']/s/'ready.json',P/'inputs'/s/'raw.json'])
  bound.update(a.values());bound.update(b.values())
  p=P/x['placement']/s
  assert sha(p/'ready.json')==receipts['placement']
  prior,unused=inventory(P/x['placement'],s,True);bound.update(prior.values())
 for name,digest in x['software'].items():
  source=E/name
  if sha(source)!=digest:raise ValueError('script changed since run: '+name)
  bound.add(source)
 bound.update([P/'src/exchange.py',P/'terrain/sampler.py',E/'bridges.json',E/'qa'/(terra.parent.name+'.json')])
 report=dict(mode='sha256 content receipts',job=job,site_inputs=info,release_sha=sha(root/'run.json'),library=sha(root/'library/manifest.json'),
    source_checks='Validated physical assembly checksums, final contexts and official terrain signatures again after joint production.')
 ledger=root/'qa/source_set.json'
 if ledger.exists():assert load(ledger)==report
 else:dump(ledger,report)
 receipt=root/'qa/signatures.sha256'
 bound.update({p for p in root.rglob('*')if p.is_file() and p!=receipt})
 text=''.join(sha(p)+'  '+str(p.relative_to(P))+'\n' for p in sorted(bound))
 if receipt.exists():assert text==receipt.read_text()
 else:receipt.write_text(text)
 print('SEALED',len(bound),'files relative to P',sha(receipt),flush=True)
if __name__=='__main__':validate(sys.argv[1])
