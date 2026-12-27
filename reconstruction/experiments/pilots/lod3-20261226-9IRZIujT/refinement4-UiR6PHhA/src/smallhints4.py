"""Find pitched skylight and repeated vent observations, with their original model request bindings."""
import sys,json,hashlib,collections,os
from pathlib import Path
root=Path(os.environ.get('V4_WORK',Path(__file__).resolve().parents[1]))
def data(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(lock):
    keys=lock['keys']
    for k,m in keys.items():
        model=root/'delivery'/'hardware'/k/'assembly.json'
        if m['assembly']!=sha(model):raise ValueError(k)
        record=data(model)
        q=root/'cases'/k;hints=[]
        for name in ('discover','roof','second'):
            src=q/(name+'.json')
            if sha(src)!=record['inputs'][src.name]:raise ValueError('source drift')
            for i,o in enumerate(data(src)['objects']):
                count=max(int(o.get('count',0)),int(o.get('cols',0)),int(o.get('rows',0)))
                kind=o['kind']
                if kind not in ('skylight','window') and not (kind=='vent'and count>=3):continue
                if len(o.get('box',[]))!=4 or min(o['box'])<0 or max(o['box'])>1000:continue
                hints.append(dict(source=name,index=i,observation=o))
        yield k,hints
def main():
    p=root/'delivery/hardware/locked.json';lock=data(p)
    out=dict(records(lock));group=collections.Counter()
    for k,obs in out.items():
        if not obs:continue
        line=collections.Counter((o['observation']['kind'],o['source']) for o in obs)
        group.update(line)
        print(k,'old',lock['keys'][k]['active'],len(obs),','.join(f'{a}.{b}={v}'for (a,b),v in line.items()),flush=True)
    print(group,len([k for k in out if out[k]]))
    dest=root/'docs/small_hints.json';tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(rows=out,source=sha(p)),ensure_ascii=False));tmp.replace(dest)
if __name__=='__main__':main()
