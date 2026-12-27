from build_library import *
C=load('wheel_priors.json')
for t in ['suv','flatbed','box_truck']:
 v,f=template(t)[0]
 examples=[np.array(x['matrix']) for s in C.values() for x in s.values() if x['kind']==t][:9]
 print('===',t)
 for name in ['weld','simplify','main','main_simple']:
  for tol in [.0001,.0005,.002,.005,.01]:
   try:
    a,b=v,f
    if 'main'in name:a,b=max(connected(a,b),key=lambda k:len(k[1]))
    if name=='weld':a,b=weld(a,b,tol)
    elif name!='main':a,b=extract(csg(a,b).simplify(tol))
    orig=verify(a,b,False)
    err=Counter(verify(world(a,m).astype('f'),b,False)['cgal'] for m in examples)
    print(name,tol,len(a),len(b),orig['cgal'],err,'min area',round(orig['min_area'],9),'dev',np.max(cKDTree(a).query(v)[0]).round(3))
   except Exception as e:print(str(e)[:50])
   if name=='main':break
