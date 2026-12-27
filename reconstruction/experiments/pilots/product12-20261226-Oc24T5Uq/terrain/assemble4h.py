"""Freeze an atomic seven-scene output. No overwrites. Baseline border4g remains immutable."""
from sources import *
from sampler import Terrain
import tempfile,shutil
def run():
    end=O/'final4h';assert not end.exists(),end
    d=Path(tempfile.mkdtemp(prefix='packing-',dir=O))
    for k in ['out','sample','qa']:(d/k).mkdir()
    report={};prior=O/'border4g';ed=O/'step4h'
    for s in os.environ['SITES'].split():
        src=ed if (ed/'out'/s/'ready.json').is_file()else prior
        shutil.copytree(src/'out'/s,d/'out'/s);shutil.copyfile(src/'sample'/(s+'.npz'),d/'sample'/(s+'.npz'))
        t=Terrain(s,prior/'out');u=Terrain(s,d/'out')
        assert t.bounds==u.bounds
        assert u.version==sha(d/'out'/s/'Terrain.npz')
        q=load(prior/'qa/border.json')[s]
        assert t.version==q['sha256']
        ch=(t.z!=u.z).any(-1)
        assert np.array_equal(t.ev,u.ev) and np.array_equal(t.mat,u.mat)
        assert not np.any(ch&((t.ev==0)|(t.group==3)|(t.mat==MAT.index('water'))))
        support=load(P/'objects/stage/qa'/(s+'_cars.json'))['cars']
        pts=np.array([p[:2]for k in support.values()for p in k['contacts']]).reshape(-1,2)
        assert np.array_equal(t(pts),u(pts))and np.isfinite(u(pts)).all()
        v=load(d/'out'/s/'ready.json')['topology']
        assert v['internal_open_edges']==v['duplicate_direction']==v['non_manifold_edges']==0 and v['euler']==1
        if src==ed:
            change=load(src/'qa'/(s+'.json'));assert change['sha256']==u.version and change['base']==t.version
            assert change['changed']==ch.sum()
            assert all(q0['nearest_m']>0. for q0 in change['entities'])
            np.savez_compressed(d/'qa'/(s+'.npz'),z=.5*(u.z[...,0]+u.z[...,2]),group=u.group,water=np.load(prior/'qa'/(s+'.npz'))['water'],evidence=u.ev,mat=u.mat,extension=u.group==13,patch=ch)
            dump(d/'qa'/(s+'_change.json'),change)
        else:
            assert not ch.any() and t.version==u.version
            shutil.copyfile(prior/'qa'/(s+'.npz'),d/'qa'/(s+'.npz'))
        r=dict(site=s,sha256=u.version,previous=t.version,branch=src.name,source_m2=q['previous_horizontal_m2'],added_m2=q['new_horizontal_m2'],
            changed_m2=ch.sum()*.25,dry_original_changed_m2=(ch&(t.group!=13)).sum()*.25,outer_changed_m2=(ch&(t.group==13)).sum()*.25,
            unchanged_vehicle_points=len(pts),checks=v,registered_bbox=q['roster_sha'])
        dump(d/'qa'/(s+'.json'),r);report[s]=r
        print(s,u.version,r['changed_m2'],v['faces'],flush=True)
    dump(d/'qa/manifest.json',report)
    d.rename(end)
if __name__=='__main__':run()
