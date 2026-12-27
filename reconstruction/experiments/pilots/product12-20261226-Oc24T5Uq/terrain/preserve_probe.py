"""Reuse a seven-point resection only when the entire solver record is byte-identical."""
from sources import *
from sampler import Terrain
import shutil
def restore(site):
    before=QA/'paired/clear4g'/(site+'.npz');after=QA/'paired/clear4h'/(site+'.npz')
    assert sha(before)==sha(after)
    for k in ['hits.npz','support_exact.npz','results.json']:
        assert sha(P/'qa/clear4g'/site/k)==sha(P/'qa/clear4h'/site/k),(site,k)
    assert Terrain(site,O/'border4g/out').version==Terrain(site,O/'final4h/out').version
    p=O/'border4g/qa'/(site+'_probe.npz')
    assert str(np.load(p)['source_hash'])==sha(before)
    q=QA/'final_support';q.mkdir(exist_ok=True)
    shutil.copyfile(p,q/p.name);print(site,'bytewise identical')
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:restore(s)
