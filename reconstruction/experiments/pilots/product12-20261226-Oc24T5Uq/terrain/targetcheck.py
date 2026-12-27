from sources import *
from sampler import Terrain
from watercheck import quant
import sys
def check(site,branch):
    here=O/branch
    q=np.load(QA/'paired/clear4e'/(site+'.npz'))
    record=np.load(here/'qa'/(site+'_focus.npz'))
    iv=record['idx'];early=record['end'];i=iv[early]
    t=Terrain(site,here/'out');u=Terrain(site,O/'v4e/out')
    xy=q['endpoint'][i,:2];raw=q['endpoint'][i,2]
    dz0=u(xy)-raw;dz1=t(xy)-raw
    assert np.allclose(dz0,q['ground_minus_endpoint'][i]) and (dz1<=dz0+.00001).all()
    older=Terrain(site);direct=older.ev==0;wet=older.mat==MAT.index('water')
    delta=(older.z[...,0].astype(float)+older.z[...,2]-t.z[...,0].astype(float)-t.z[...,2])*.5
    assert np.array_equal(t.z[wet],older.z[wet])
    assert (t.z-older.z).max()<1.e-6
    assert np.array_equal(t.z[older.group==3],older.z[older.group==3])
    first=delta[direct]
    stats=dict(accepted=len(i),before=quant(dz0),after=quant(dz1),high_before=int((dz0>2).sum()),high_after=int((dz1>2).sum()),locally_improved=int((dz1<dz0-.005).sum()),above_25cm=int((dz1>.25).sum()),
               Max_change_from_first_release_m=float(delta.max()),direct_centre_decrease_gt_10cm=int((first>.10).sum()),wet_changed=0,vehicle_pads_changed=0)
    np.savez_compressed(here/'qa'/(site+'_targets.npz'),idx=i,xy=xy,z_measured=raw,delta0=dz0,delta1=dz1,supported=record['compatible'][early])
    dump(here/'qa'/(site+'_targets.json'),stats)
    print(site,stats['accepted'],stats['high_before'],stats['high_after'],stats['locally_improved'],stats['direct_centre_decrease_gt_10cm'],np.round(np.c_[dz0,dz1],2).tolist())
if __name__=='__main__':
    for site in sys.argv[2:]or os.environ['SITES'].split():check(site,sys.argv[1])
