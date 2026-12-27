from core import *
from pathlib import Path
from collections import Counter
X=Path(__file__).resolve().parents[1];p=X/'private/facades';i=load(p/'manifest.json');b=load(p/'bound.json');q={row['id']:row for row in b};assert len(q)==len(b)==sum(len(t['pairs'])for t in i.values());out={};c=Counter();stats=Counter()
for k,r in i.items():
 a=[q[k+':'+str(j)]for j in range(len(r['pairs']))];choices=[z['choice']for z in a];tokens=[z['key']for z in a];stats[(r['site'],len(a))]+=1
 for v,w in zip(a,r['pairs']):
  ticket=p/v['key']/'receipt.json';assert sha(ticket)==v['receipt'];t=load(ticket);assert t['answers'][v['row']-1]==v['choice'] and t['job']['rows'][v['row']-1]==dict(id=v['id'],hash=w['sha']) and sha(p/w['file'])==w['sha'] and sha(ticket.parent/'answer.txt')==t['response'] and t['job']['source']==sha(p/'manifest.json')
 supported=r['still_default'] and len(a)==2 and len(set(choices))==1 and choices[0]not in ['unknown','concrete'];fine=supported and min(min(w['fill'])for w in r['pairs'])>=.20 and min(w['common_ratio']for w in r['pairs'])>=.75 and min(min(w['px'])for w in r['pairs'])>=60. and ((r['role']=='roof' and choices[0] in ['metal','tile'])or(r['role']=='wall'and choices[0]in ['brick','glass']))
 category='unjudged' if not a else 'one_pair' if len(a)==1 else 'conflict' if choices[0]!=choices[1] else choices[0];c[category]+=1;out[k]=dict(site=r['site'],id=r['id'],still_default=r['still_default'],labels=choices,tokens=tokens,supported=supported,for_inspection=fine,role=r.get('role'),group=r.get('group'),area_m2=r.get('area'),category=category)
save(X/'vision/secondary.json',dict(buildings=out,classes=dict(c),evidence={s:[stats[s,k]for k in range(3)]for s in sites},manifest=sha(p/'manifest.json'),answers=sha(p/'bound.json'),scope='Not automatic material assignments. Agreement between observations is not ground truth.'))
