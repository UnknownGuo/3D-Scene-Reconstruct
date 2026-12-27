from audit import *
for case in sys.argv[1:]:
 os.chdir(ROOT/'runs'/case);c,j,A=runtime();k=c['target']
 for folder in [src(c['coarse']),Path('.')]:
  db=bundles(folder)
  for sfx in ('.wall','.core'):
   body=tris(db,k+sfx);roof=tris(db,k+'.roof');T=np.vstack([body,roof])
   i,j,a,b=checks.intersect(T,T,True)
   print(case,'prior' if folder!=Path('.') else 'new',sfx,'body faces',len(body),'self',len(i),'wall',sum(j<len(body)),'roof',sum(i>=len(body)),flush=True)
   if len(i)>0:
    print('span',np.quantile(np.linalg.norm(b-a,axis=1),[0,.5,1]),'first',i[:4],j[:4],a[:2])
    if folder==Path('.') and sfx=='.core':
        print('triangles',T[i[0]],T[j[0]])
