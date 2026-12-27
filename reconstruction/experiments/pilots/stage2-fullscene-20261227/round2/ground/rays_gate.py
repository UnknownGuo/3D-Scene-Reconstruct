"""Frozen full ray roster. Additional paired check includes observed intercepts."""
from ground import P, PRIOR, HERE, load, sha, require, np, json, os, sys, Path

def compare(base,after):
    return all(base[k]['rays']==after[k]['rays'] and
               all(set(after[k][s])<=set(base[k][s]) for s in ('early','dual'))
               for k in ('wheel','wall_foot'))

def contact(path):
    result=load(path/'results.json');roster=P/'work/lines'/result['site']/'rays.json'
    require(result['observations']==sha(roster),'wrong ray roster')
    source=load(roster);a={}
    with np.load(path/'hits.npz',allow_pickle=False) as hits:
        for k in ('wheel','wall_foot'):
            use=hits['type']==source['kind'].index(k);r=result['candidates'][k]
            require(int(use.sum())==r['early'] and source['groups'][k]['rays']==r['rays'],'missing rays')
            a[k]=dict(rays=r['rays'],early=hits['index'][use].tolist(),dual=hits['index'][use&hits['confirmed']].tolist(),
                      inferred_dual=r['dual_view'],targets=hits['target'][use].tolist())
    return a,result

def cast(site,mesh,dest):
    # $V uses the CPU-only LLVM mode of the lab's installed Mitsuba plugin. Keep
    # caches under this job, and invoke the exact production roster and script.
    import argparse
    require(HERE in dest.resolve().parents and not (dest/site).exists(),'non-empty or unauthorized ray output')
    require(site in os.environ['SITES'].split() and not os.environ['CUDA_VISIBLE_DEVICES'],'roster / no GPUs')
    os.environ['HOME']=str(HERE/'runtime');(HERE/'runtime').mkdir(exist_ok=True)
    os.environ['DRJIT_NUM_THREADS']='3'
    sys.path.append(str(Path(os.environ['RT']).parents[1]/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
    import check_clearance as cc
    cc.dr.set_thread_count(3)
    require(cc.mi.variant()=='llvm_ad_rgb' and Path(cc.__file__)==P/'src/check_clearance.py','CPU or kernel mismatch')
    cc.run(site,argparse.Namespace(mesh=mesh,rays=P/'work/lines',dest=dest))
    return contact(dest/site)
