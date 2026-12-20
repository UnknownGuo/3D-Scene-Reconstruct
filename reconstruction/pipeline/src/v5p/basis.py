"""Read a single V5-01 baseline while making new, isolated development products."""
from core import *
from core import folder as baseline
CFG=load(P/'configs/v5p/study.json')
DEST=P/'releases/v5-01p'

def target(site):
    check(site in sites,'unknown site')
    out=base(site)/'v5-01p'
    check(out.is_dir() and not out.is_symlink(),'invalid destination')
    return out

def inputs(s):
    root=baseline(s)
    expected=load(P/'releases/v5-01/manifest.json')['files']
    for k in ['land.npz','water.npz','plane.npz','grid.npz','evidence.npz','domain.json','inventory.json','windows.json']:
        path=root/k
        check(sha(path)==expected[str(path.relative_to(P))],'development baseline changed')
    return [dict(np.load(root/(k+'.npz'))) for k in ['grid','plane','land']]

def sources(s):
    d,mp,cloud,dp,fs=geo(s)
    mask_files={n:h for n,h,*_ in load(baseline(s)/'evidence.json')['frames']}
    check(list(fs)==load(baseline(s)/'domain.json')['views'],'camera order changed')
    check(set(fs)==set(mask_files),'incomplete masks')
    hashes=load(work(s)/'dev_input.json')['dense']
    for n in fs:
        p=d/'images'/n
        check(sha(p)==hashes[n],'image changed')
        k=baseline(s)/'seg'/(Path(n).stem+'.npz')
        check(sha(k)==mask_files[n],'mask changed')
    return d,mp,cloud,dp,fs

def get_sites():
    result=sys.argv[1:] or sites
    check(set(result)<=set(sites),'use registered sites only')
    return result
