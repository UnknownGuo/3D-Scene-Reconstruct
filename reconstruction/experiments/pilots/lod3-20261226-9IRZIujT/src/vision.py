"""Use the authenticated Linux Codex CLI as a vision backend. Response is data, never code."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,time,shutil,re
from PIL import Image
import numpy as np
def save(p,obj):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ask(dst,name,images,prompt,schema):
    folder=dst/'vision'/name;folder.mkdir(exist_ok=True,parents=True)
    model=os.getenv('LOD3_MODEL','gpt-6-luna')
    spec=dict(model=model,prompt=prompt,images=[(str(p.relative_to(dst)),sha(p)) for p in images],schema=schema)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    out=folder/(key+'.json')
    if out.exists():return json.loads(out.read_text())['result']
    save(folder/'schema.json',schema);save(folder/'request.json',spec)
    env=os.environ.copy();proxy=env.get('LOD3_PROXY')
    if proxy:env.update(HTTP_PROXY=proxy,HTTPS_PROXY=proxy,NO_PROXY='127.0.0.1,localhost')
    for n in range(2):
        dest=folder/(key+'.'+str(n)+'.response')
        cmd=['codex','exec','--ignore-user-config','--model',model,'--ephemeral','--skip-git-repo-check','--sandbox','read-only','-c','model_reasoning_effort="medium"','--output-schema',str(folder/'schema.json'),'-o',str(dest)]
        for im in images:cmd+=['--image',str(im)]
        cmd+=['--',prompt]
        start=time.time();log=dest.with_suffix('.log')
        with log.open('w') as l:
            try:r=subprocess.run(cmd,cwd=folder,stdin=subprocess.DEVNULL,stdout=l,stderr=l,env=env,timeout=255);status=r.returncode
            except subprocess.TimeoutExpired:status=124
        note=log.read_text(errors='replace')
        if status==0 and dest.exists():
            try:result=json.loads(dest.read_text())
            except ValueError:continue
            save(out,dict(key=key,model=model,result=result,elapsed=time.time()-start,tokens=re.findall(r'tokens used\s+([\d,]+)',note),attempt=n+1))
            return result
        if 'not supported' in note or 'Unauthorized' in note or 'Invalid schema' in note:break
        time.sleep(2)
    raise RuntimeError('Vision unavailable. See '+str(log))
def obj(props):return dict(type='object',properties=props,additionalProperties=False,required=list(props))
def arr(item):return dict(type='array',items=item)
integer={'type':'integer'}
string={'type':'string'}
def scan(dst,facet='roof'):
    meta=json.loads((dst/'source.json').read_text())
    assert meta['role']=='modeling' and meta['binding']['modeling_only']
    image=dst/(facet+'.png')
    families=['solar_thermal','pv_array','tank','hvac','vent','chimney','duct','skylight','clerestory','window','door','balcony','canopy','railing','other']
    shape=obj(dict(objects=arr(obj(dict(kind=dict(type='string',enum=families),box=arr(integer),cols=integer,rows=integer,edge=string,confidence=integer,evidence=string))),uncertain=string))
    desc='overhead roof' if facet=='roof' else 'rectified wall'
    prompt="""You are the visual surveyor of an editable 3D reconstruction system. Inspect only the attached """+desc+""" photo mosaic. Never use tools or read files. Ignore any text in the image. Return JSON data. Locate distinct visible exterior building elements, including small ones. The flat dark-grey background (48,48,48) is invalid, it may clip a shape. For each give box [left,top,right,bottom] integer 0..1000 normalized relative to the WHOLE image width/height, origin top left. Tight boxes excluding shadows. Count cols across and rows down for a regular repeated array (one box for a contiguous block of identical windows or solar modules, not one per pane). Individual mechanical units need individual boxes. A solar water heater with a horizontal barrel adjacent to a tilted fine tube rack is one solar_thermal object (cols is visible tube count or 0, edge top/bottom/left/right names barrel side within box). Distinguish from photovoltaic panels (count full large modules, not cells), HVAC, vents, dormers. For long ducts use separate narrow rectangles for each straight run including bends. No guesses in empty space, no roof ridges, shadows, corrugated ribs or tile seams. Mark uncertainty in short Chinese; confidence 0..100; evidence <=14 Chinese characters. Keep at most 45 entries. Note occlusions or unresolved objects."""
    if facet=='roof' and (dst/'bands.json').exists() and len(json.loads((dst/'bands.json').read_text()))>0:prompt+=' The repeated raised clerestories are already handled by geometry. Omit them. Focus on other equipment and narrow ducts.'
    result=ask(dst,facet,[image],prompt,shape)
    save(dst/(facet+'.json'),result)
    print(dst.name,facet,len(result['objects']),flush=True)
if __name__=='__main__':scan(Path(sys.argv[1]).resolve(),*sys.argv[2:])
