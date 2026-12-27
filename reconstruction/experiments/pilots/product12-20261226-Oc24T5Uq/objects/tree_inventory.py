from support import *
def inspect(site):
 d,z=raw(site);store={};counter=Counter();errors=[]
 for x in rows(d,'T'):
  v=original(x,z,'v');f=original(x,z,'f')
  c=connected(v,f)
  n=x['props'].get('stem_count')
  if n:
   q=[(len(h),len(g)) for h,g in c]
   first=next((i for i,(nv,nf) in enumerate(q) if nf==64 and nv==34),len(q))
   st=q[first:]
   counter.update([len(st)==n*3])
   if sum(m==(34,64) for m in st)!=n:errors.append((oid(x),n,q[:10]))
  else:
   q=[(len(h),len(g)) for h,g in c]
  store[oid(x)]=dict(stems=n,blocks=q,object_id=oid(x),z0=float(v[:,2].min()),z1=float(v[:,2].max()))
 print(site,len(store),counter,len(errors),errors[:2]);dump('qa/'+site+'_trees_input.json',store)
if __name__=='__main__':
 for s in SITES:inspect(s)
