from mesh import *
import trimesh as tm
def naked(f):
 e=np.stack([f.ravel(),f[:,[1,2,0]].ravel()],1)
 u,i,c=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
 return e[i[c==1]]
def split_T(v,f,eps=5.e-5):
 for j in range(500):
  done=True
  for a,b in naked(f):
   r=v[b]-v[a];d=v-v[a];t=d@r/(r@r)
   kk=np.flatnonzero((sq(d-t[:,None]*r)<eps**2)&(t>1.e-5)&(t<1.-1.e-5))
   if not len(kk):continue
   u=kk[np.argmin(t[kk])]
   h=np.flatnonzero((f==a).any(1)&(f==b).any(1))
   if len(h)!=1:continue
   i=h[0];c=next(w for w in f[i] if w not in [a,b])
   if c==u:continue
   f[i]=[a,u,c];f=np.vstack((f,[u,b,c]))
   done=False;break
  if done:break
 return reindex(v,f)
def trace(v,f):
 e=naked(f)
 print(len(e),len(f))
 for a,b in e:print(a,b,v[a].round(4),v[b].round(4))
def openloop(v,f):
 e=naked(f);out=[]
 for k in list(map(tuple,e)):
  pairs=list(map(tuple,e))
  break
 else:return []
 while len(pairs):
  a,b=pairs.pop(0);q=[a,b]
  while b!=a:
   cand=[p for p in pairs if p[0]==b]
   if not cand:raise ValueError(q)
   p=cand[0];pairs.remove(p);b=p[1];q.append(b)
  out.append(q[:-1])
 return out
def cap(v,f):
 for loop in openloop(v,f):
  for i in range(1,len(loop)-1):f=np.vstack((f,[loop[0],loop[i+1],loop[i]]))
 return reindex(v,f)
def truck(label):
 a=np.load(ASSETS/'box_truck.npz');V,F,n=a['v'],a['f'],a['names']
 return split_T(*weld(V,F[n[F[:,0]]==label],5e-5))
if __name__=='__main__':
 for label in ['body','door','wheel-back-left']:
  v,f=truck(label)
  print(label,verify(v,f,False))
  for b in connected(v,f):
   print(len(b[1]),counts(b[1]),vol(b[0][b[1]]))
   if sum(counts(b[1])):
    trace(*b)
    try:print('caps',verify(*cap(*b),False))
    except Exception as e:print(e)
