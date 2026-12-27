from mesh import *
proof=C.CDLL(str(E/'detail.so'))
proof.witnesses.argtypes=[dp,ci,ip,ci,ip,ci];proof.witnesses.restype=ci
def detail(v,f):
 v=dv(v);f=iv(f)
 res=np.empty((500,2),dtype=np.int32)
 n=proof.witnesses(v,len(v),f,len(f),res,len(res));assert n>=0
 return res[:n]
if __name__=='__main__':
 for t in ['suv','box_truck']:
  v,f=template(t)[0]
  matrices=[x['transform'][0]for x in load('first/qa/a_full_cars.json')['cars'].values() if x['kind']==t]
  bad=[detail(world(v,np.array(m)).astype('f'),f) for m in matrices]
  ids=np.unique(np.vstack(bad))
  print(t,len(ids))
  for k in ids[:22]:print(k,f[k],v[f[k]].round(7).tolist())
