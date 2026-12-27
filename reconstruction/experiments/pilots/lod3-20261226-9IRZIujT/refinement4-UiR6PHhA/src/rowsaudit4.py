"""Check all indexed classifications. Empty detections on free surveys do not imply a validated absence."""
from pathlib import Path
from collections import Counter
import json
import os
D=Path(os.environ.get('V4_WORK',Path(__file__).resolve().parents[1])).resolve()
def read(f):return json.loads(f.read_text())
def run():
    rows=read(D/'inventory'/'cohort.json')['rows'];unresolved=[];extra=[];buckets=Counter();pages=Counter()
    def check(q,k,fn,expected,field):
        reply=read(q/fn)['findings'];got=Counter(x[field]for x in reply);buckets[k]+=len(expected);pages[k]+=1
        for i in expected:
            if got[i]!=1:unresolved.append((str(q.relative_to(D)),fn,i,got[i]))
        for i in got:
            if i not in expected:extra.append((str(q.relative_to(D)),fn,i))
    for k in rows:
        q=D/'cases'/k
        v=read(q/'probes.json')
        if v['rows']:check(q,'probe','verdict.json',range(len(v['rows'])),'index')
        for name in ['questions','rescue']:
            for group in read(q/(name+'.json'))['blocks']:
                check(q,name,Path(group['name']).stem+'.json',[i['index']for i in group['rows']],'index')
        for group in read(q/'volumes.json')['pages']:
            check(q,'volume',Path(group['file']).stem+'.json',[i['id']for i in group['tags']],'id')
    data=dict(rows=buckets,pages=pages,unanswered=unresolved,extra=extra)
    print(data)
    (D/'inventory'/'answers_audit.json').write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':run()
