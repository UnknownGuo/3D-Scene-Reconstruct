"""Sensor adapters only. All solving routines operate in scene-local coordinates."""
from pathlib import Path
from dataclasses import dataclass
import os,json,hashlib
import numpy as np
from scipy import ndimage as nd
from exchange import MAT,EV,default
HOME_T=Path(__file__).resolve().parent
P=HOME_T.parent
O=Path(os.environ.get('TERRAIN_REPLAY',HOME_T)).resolve()
if O!=HOME_T:
    assert O.parent==HOME_T/'rechecks' and O.name.startswith('run-') and O.is_dir()
R=Path(os.environ['PIPE']);S=Path(os.environ['SIX']);A=Path(os.environ['A']);M=Path(os.environ['M44'])
OUT=O/'out';QA=O/'qa'
def load(p):return json.loads(Path(p).read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=1,default=default,allow_nan=False)+'\n')
    q.replace(p)
def bind(d,p,expect=None):
    h=sha(p)
    if expect is not None:assert h==expect,p
    # Stable logical names in provenance. The actual input file is always hashed above.
    logical=HOME_T/p.relative_to(O) if O!=HOME_T and p.is_relative_to(O) else p
    d[str(logical)]=h
    return p
from observations import Observation
def scene(site):
    assert site in os.environ['SITES'].split()
    p=S/site
    deps={}
    w=load(bind(deps,P/'objects/wheel_priors.json'))[site]
    if (p/'terrain_input.npz').is_file():
        case=load(bind(deps,p/'case.json'))
        a=load(bind(deps,p/'job.json'))
        assert case['site']==a['id']==site and a['cell_m']==.5 and a['unit']=='m'
        assert case['binding']['modeling_only'] and all(j['role']=='modeling'for j in a['frames'])
        def base(s):
            channel=a['base'][s];return np.load(bind(deps,R/channel,a['files'][channel]),allow_pickle=False)
        original=base('land.npz');mat=base('material_views.npz')
        x=np.load(bind(deps,p/'terrain_input.npz'))
        z=x['h'].astype('f'); wet=x['w'];lev=x['level'].astype('f')
        cls=x['cls'];src=x["src"];src[wet>0]=wet[wet>0];rgb=mat['rgb'];cap=original['cap'].astype('f')
        assert np.array_equal(original['w'],wet) and np.array_equal(lev,original['level'],equal_nan=True)
        assert np.array_equal(np.isfinite(lev),wet>0)
        obj=np.asarray(base('built.npy'),bool)
        unstable=x['quarantine'] | x['pending']
        confirmed=(src==1)&~unstable&~x['changed']&np.isfinite(z)
        risky=np.isfinite(cap)&(z>cap+.45)&~confirmed
        unstable|=risky
        observed=confirmed&~obj
        deck=None
        bp=M/'trials/deck42'
        if load(bp/'local.json')['sources']['deck']['frame_key']==site:
            bind(deps,bp/'local.json')
            deck=np.load(bind(deps,bp/'deck-actual.npy'))
            assert deck.ndim==3 and deck.shape[1:]==(3,3)
        return Observation(np.zeros(2),z,cls,rgb,cls.copy(),src,lev,cap,obj,observed,x['E'],unstable,deps,w,deck)
    # Closure source has its own frame metadata, source field and exterior domain.
    p=A/'work/A'
    raw=load(bind(deps,p/'evidence.json'));pack=load(bind(deps,p/'pack.json'))
    origin=np.array(pack['geometry']);cfg=raw['grid']
    assert cfg['step']==.5
    xy=np.array([cfg['x0'],cfg['y0']])-origin[:2]
    x=np.load(bind(deps,p/'ground.npz'));d=np.load(bind(deps,p/'base.npz'))
    prov=np.load(bind(deps,p/'provenance.npz'));repl=np.load(bind(deps,A/'checks/replacement.npz'))
    rgb=np.load(bind(deps,A.parent.parent/'work/A/cloud.npz'))['rgb']
    z=np.load(bind(deps,p/'floor.npz'))['z']-np.float32(origin[2])
    obj=x['building'];cls=x['cat'];wet=cls==6
    confirmed=prov['observed']&x['domain']&~obj&(repl['layer']==0)&(x['raw_support']|d['observed'])
    bad=(repl['risk']&6)>0
    valid=d['e'];src=np.where(confirmed,1,np.where(x['domain']&(repl['layer']!=10),2,4)).astype('u1')
    src[~np.isfinite(z)]=0
    src[wet]=2
    # Dense reference at a lower surface is only a ceiling when observed as ground.
    cap=np.where(d['observed']&np.isin(d['label'],[2,4,5])&~obj,d['top']-np.float32(origin[2])+.12,np.nan).astype('f')
    lev=np.where(wet,z,np.nan)
    assert np.isfinite(lev[wet]).all() and z.shape==(cfg['ny'],cfg['nx'])
    assert np.allclose(xy,[-cfg['nx']*.25,-cfg['ny']*.25])
    # Prior free-space samples were made with the same model-only cameras. Recover their
    # conservative upper bounds in local metres; missing measurements imply no bounds.
    ray_cap=np.full(z.shape,np.inf,'f')
    with np.load(bind(deps,A/'checks/fit.npz')) as ray:
        inside=np.isfinite(ray['cap'])
        r=ray['r'][inside];c=ray['c'][inside]
        assert np.allclose(xy+(np.c_[c,r]+.5)*.5,ray['xy'][inside]-origin[:2],rtol=0,atol=.0001)
        ray_cap[r,c]=ray['cap'][inside]-origin[2]
    return Observation(xy,z,cls,rgb,d['label'],src,lev,cap,obj,confirmed,valid,bad,deps,w,ray_cap=ray_cap)
if __name__=='__main__':
    import sys
    for site in sys.argv[1:]:
        q=scene(site);print(site,q.shape,q.xy,q.observed.sum(),len(q.wheels),q.deck is not None)
