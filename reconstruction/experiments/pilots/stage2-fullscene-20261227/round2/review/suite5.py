"""Run every named gate, keep failures, return nonzero even when later tests pass."""
from core import *
import sys,subprocess,os,time
root=Path(sys.argv[1]);root.mkdir(exist_ok=False,parents=True);rows=[]
def call(fn,site='all',**extra):
 cmd=[sys.executable,fn];t=time.monotonic();ret=subprocess.run(cmd,env=dict(os.environ,**extra),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=450);f=root/(site+'-'+Path(fn).stem+'.log');f.write_bytes(ret.stdout);rows.append(dict(site=site,file=fn,code=sha(fn),rc=ret.returncode,seconds=time.monotonic()-t,log=f.name,sha=sha(f),args=extra));print(site,fn,ret.returncode,flush=True)
for s in sites:
 env=dict(SCENE='assembled_d5/'+s,CASE='assembled_d5/'+s+'/rt',DUP='replay_d5/'+s)
 for k in ('rt','seal','blender','review','export_contact','repeat','probes'):call('checks/test_'+k+'.py',s,**env)
for k in ('switch5','glint5','bases5','cardopt5','optix5','edges5','joined5','ct5','links5'):call('review/test_'+k+'.py',CARDS='private/clean5')
for k,env in [('light5',dict(SCENE='assembled_d5/industrial')),('batch',dict(SCENE='assembled_d5/a_full')),('fair',dict(G2='ground_d/out',R2_CHECK=' '.join(sites))),('curb',dict(BOX='private/curb2')),('bankD',dict(DRY='ground_d/out'))]:call('review/test_'+k+'.py',**env)
for k,env in [('dense',dict(DENSE='raw/vineyard')),('rawchain',dict(CASCADE='rawchain/vineyard/run')),('joint',dict(FIT='seat_v5/reservoir')),('photos',dict(CARDS='private/clean5'))]:call('checks/test_'+k+'.py',**env)
call('checks/test_photos.py','facade',CARDS='private/clean_attach5');save(root/'index.json',rows);print('failures',[(r['site'],r['file'])for r in rows if r['rc']]);sys.exit(int(any(r['rc']for r in rows)))
