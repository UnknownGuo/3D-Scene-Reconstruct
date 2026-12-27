from pieces import *
from rayproof import *
from precision import *
for p in sys.argv[1:]:
  s,k=p.split('/');objs=inventory(s);q=objs[k];c=fixed(q,Terrain(s),cache(s));reference(c,objs)
  a,*_=shape_stats(q,c,c['old']);m=(c['description']['noise_m']or .04)
  print(p,'old',[(j,round(a[j].get('mean_clipped_1m',-1),3))for j in ('wall','roof','overall')], 'noise',round(m,3))
  for mode in modes(c):
    try:
        v=build(c,mode);b,ids,Q,d=shape_stats(v,c);w,ste=coherent(v,True);e=proven_faces(v,c,ids,Q,d)
        pr=stats(c,v);t=pr['totals']['all'];r=pr['new_blocks']
        print(mode,[(j,round(b[j].get('mean_clipped_1m',-1),3))for j in ('wall','roof','overall')], 'delta30',t['new_near']-t['old_near'],'free',t['old_free'],t['new_free'],'new',r['candidate_rays'],r['confirmed_far_rays'],r['max_cells'],r['serious'],'errors', [(j,w[j]['groups'],w[j]['violations'],round(w[j]['worst'][0]['mm'],4))for j in w],'obs',e['observed'])
        print('foot',footprint(v,c),'x',check_neighbors(v,objs)['intersections'])
        if r['serious']>0:print(r['examples'][:2])
        if mode.startswith('cylinder_light'):emit(M/'lights_preview',v)
    except ValueError as er: print(mode,str(er)[:300])
