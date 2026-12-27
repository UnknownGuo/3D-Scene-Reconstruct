"""Validate known primary model reply caches by request signature, JSON and crop hashes."""
from offline4 import *
from collections import Counter
def scan(keys=None):
    records=read(ROOT/'inventory/cohort.json')['rows'];counts=Counter();cases=Counter();problems=[];replies={};versions=Counter()
    for ix,k in enumerate(keys or records):
        start=PARENT/'jobs'/records[k]['tag']/k
        for base in [start,ROOT/'cases'/k,ROOT/'reconsider'/k,ROOT/'round'/k,ROOT/'roofstudy'/k]:
            if not base.exists():continue
            for path in sorted(base.glob('vision/*/request.json')):
                short=path.relative_to(PARENT)
                try:
                    request0=read(path)
                    versions[request0['model']]+=1
                    for n,stamp in request0['images']:
                        require((base/n).resolve().is_relative_to(base.resolve())and Path(n).suffix in ('.png','.jpg','.webp'),'bad origin')
                        require(sha(base/n)==stamp,'source image differs')
                    obj,b,c=match(path.parent,request0)
                    replies[str(short)]=[sha(path),b,c];counts['survey'if base==start else base.parent.parent.name]+=1;cases[k]+=1
                except Exception as exc:problems.append([str(short),str(exc)])
        if ix%20==19:print(ix+1,counts,len(problems),flush=True)
    res=dict(requests=counts,cohort=cases,checked=len(replies),problems=problems,replies=replies,models=versions)
    if not keys:(ROOT/'docs/visual_cache.json').write_text(json.dumps(res,ensure_ascii=False))
    print(len(cases),len(replies),versions,'unmatched',len(problems),problems[:8])
if __name__=='__main__':scan(sys.argv[1:]or None)
