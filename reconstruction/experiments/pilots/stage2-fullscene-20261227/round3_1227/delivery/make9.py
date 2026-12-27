from pathlib import Path
import json,sys,hashlib
from collections import Counter
X=Path(__file__).resolve().parents[1];D=X/'delivery';k=sys.argv[1];h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());q=L(D/(k+'.payload'));P=X/'assess8/locator.json';seen=L(P);assert set(seen)==set(t['k']for t in q['cases']);q['checks']['assess8/locator.json']=h(P)
for t in q['cases']:
 hits=seen[t['k']];assert all(t['pose']==hits[g]['pose']for g in ['D5','R3']);t['first']=hits
show=Counter(t['first']['R3']['target_count']>0 for t in q['cases']);q['visible']=show[True];q['miss']=show[False];print('LOCATED',show)
text=json.dumps(q,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/');template=(D/'template9.html').read_text();assert template.count('@@PAYLOAD@@')==1;page=template.replace('@@PAYLOAD@@',text);out=D/k/'index.html';print('BUILD',len(page),hashlib.sha256(page.encode()).hexdigest(),flush=True)
if len(sys.argv)>2:assert out.read_text()==page
else:
 with out.open('x') as f:f.write(page)
