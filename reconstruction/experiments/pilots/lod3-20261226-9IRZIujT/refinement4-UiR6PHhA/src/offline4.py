"""Exact-match, read-only visual inference replay for newly generated registered photo crops.
Rebuilds each request and checks its model, prompt, schema, file names and image contents.
No network calls, old LoD3 decision files, or approximate cache hits."""
import os,sys,runpy,hashlib,json,re
from pathlib import Path
import vision
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def require(v,reason):
    if not v:raise ValueError(reason)
def request(dst,images,prompt,schema):
    return dict(model=os.getenv('LOD3_MODEL','gpt-6-luna'),prompt=prompt,images=[[str(im.relative_to(dst)),sha(im)]for im in images],schema=schema)
def signature(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
def match(src,spec):
    identity=signature(spec)
    answer=src/(identity+'.json')
    require(answer.is_file()and not answer.is_symlink(),'Cache miss for '+src.parent.name+'/'+src.name+' '+identity)
    obj=read(answer);require(obj['key']==identity and obj['model']==spec['model'],'Wrong request digest')
    orig=src/(identity+'.'+str(int(obj['attempt'])-1)+'.response')
    require(read(orig)==obj['result'],'Unverified reply')
    return obj,sha(answer),sha(orig)
def replay(dst,name,images,prompt,schema):
    work=Path(os.environ['V4_WORK']).resolve()
    require(work.parent==ROOT/'work' and work!=ROOT,'Wrong destination')
    relative=dst.resolve().relative_to(work);parts=relative.parts
    require(len(parts)==3 and parts[0]in ('survey','cases','round','reconsider','roofstudy'),'Unsupported inference destination '+str(relative))
    require(re.fullmatch('[a-zA-Z0-9_-]+',name)and all(i.resolve().is_relative_to(dst.resolve())and i.suffix in ('.png','.jpg','.webp')for i in images),'Unsafe input')
    k='/'.join(parts[1:]);cohort=read(ROOT/'inventory/cohort.json')
    require(k in cohort['rows'] and cohort['modeling_only']and not cohort['formal'],'Unregistered reference')
    src=(PARENT/'jobs'/cohort['rows'][k]['tag']/k if parts[0]=='survey'else ROOT/relative)/'vision'/name
    spec=request(dst,images,prompt,schema);signature0=signature(spec)
    store=dst/'vision'/name;store.mkdir(parents=True,exist_ok=True)
    vision.save(store/'request.json',spec)
    obj,receipt,response=match(src,spec)
    vision.save(store/(signature0+'.json'),obj)
    vision.save(store/'offline.json',dict(source=str(src.relative_to(PARENT)),key=signature0,reply=receipt,response=response,modeling_only=True,online=False))
    print('exact request',relative,name,signature0[:12],flush=True)
    return obj['result']
if __name__=='__main__':
    script=Path(sys.argv[1]).resolve();args=sys.argv[2:]
    require(script.parent in (PARENT/'src',ROOT/'src')and script.suffix=='.py','Unregistered stage')
    vision.ask=replay;sys.argv=[str(script)]+args
    if script==PARENT/'src'/'vision.py':vision.scan(Path(args[0]).resolve(),*args[1:])
    else:runpy.run_path(str(script),run_name='__main__')
