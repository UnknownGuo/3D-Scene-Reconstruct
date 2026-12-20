import re
def match(chunk,lab):
 def words(s):return re.findall('[a-z0-9]+',str(s).lower())
 key=words(lab)
 if not key:return None
 rank=[]
 for c in chunk:
  terms=[words(p) for p in c['prompt'].split('.')]
  rank.append(2 if key in terms else len(set(key)&set(sum(terms,[])))/len(set(key)))
 return chunk[rank.index(max(rank))] if rank and max(rank)>=.5 and rank.count(max(rank))==1 else None
