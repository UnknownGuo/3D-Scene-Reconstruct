"""Additional object-pair audit. Separate plant interpenetration from structural contact."""
from recheck import *
def family(k):
 return {'vehicle':'car','canopy':'canopy','trunk':'trunk','shrub':'shrub','bridge':'bridge','pier':'pier'}[k]
def inspect(s):
 p,_=inventory(OUT,s,True)
 values=[];boxes=[];attrs=[]
 for key,path in p.items():
  q=checked(path,s,key)
  m=meshdata(q,True);v,f=m
  b=BBox(v)
  boxes.append(sh.box(*b[0,:2],*b[1,:2]))
  values.append(m);attrs.append((family(q['kind']),key,q['meta'].get('assembly',key)))
 index=sh.STRtree(boxes)
 left,right=index.query(boxes,predicate='intersects')
 examined=Counter();hits=[];related=Counter()
 for i,j in zip(left,right):
  if i>=j:continue
  u,oid,a=attrs[i];w,key,b=attrs[j]
  group='-'.join(sorted((u,w)))
  if u==w=='car' and a==b:continue # combined assembly validated by CGAL
  if u==w=='canopy':continue # tree crowns may overlap
  examined[group]+=1
  h=collide(values[i],values[j])
  if h:
   related[group]+=1
   hits.append(dict(left=oid,right=key,group=group,same_assembly=a==b,**h))
 print(s,'candidates',dict(examined),'hits',dict(related),flush=True)
 dump(OUT.parent/'qa/within'/(s+'.json'),dict(examined=examined,groups=related,hits=hits))
if __name__=='__main__':
 for s in SITES:inspect(s)
