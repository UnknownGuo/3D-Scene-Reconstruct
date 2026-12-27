from secondlook import *
from deck4 import level
def report(k):
 q=DATA/k
 s=load(q/'rows.json')if (q/'rows.json').exists()else {}
 m=s.get('model',{})
 a,b=critiques(q),answer(q)
 marks=lambda t:[x['kind'] for x in load(q/(t+'.json'))['objects']if x['kind'] in ('solar_thermal','tank','pv_array')] if (q/(t+'.json')).exists()else []
 if s.get('machines',[]):
    l=s['machines'];r=Roof(q);cs=np.array([p['xy']for p in l]);z=m['z']
    print(k,'ROW',np.round([r.zz,z,m['spacing'],m['w']],2),len(l),Counter(o['kind']for o in b.values()),'floor',level(r,cs,z))
    if len(sys.argv)>1:
       G=r.d['depth'];y,x=np.where(np.isfinite(G)&r.mask);sel=cKDTree(cs).query(np.c_[x,y]*r.s)[0]<3
       print('nearby delta',Counter(np.round(G[y[sel],x[sel]]-z,1)).most_common(8))
       print('RAYS',[(t['n'],round(t['z'],2),round(t['w'],2),round(t['rms'],2))for t in tracks(q)if abs(t['u']@m['u'])>.987 and .75<t['w']/m['w']<1.38][:28])
       for i,o in enumerate(l):
          ans=b.get('row'+str(i),{})
          print(i,np.round(o['xy'],2),o['multiview'],len(o['detected']),o['neighbours'],ans.get('kind'),len(ans.get('barrel_columns',[])),len(ans.get('collector_columns',[])),ans.get('confidence'))
    return
 cn={'solar_thermal':'H','pv_array':'P','tank':'T'}
 todo=[''.join(cn[j]for j in marks(t))or'-'for t in ['roof','second','discover']]
 hits={name: o for rr in (a,b) for name,o in rr.items() if o['kind'] in cn}
 if not hits and todo==['-']*3 and len(sys.argv)==1:return
 print(k,','.join(todo),' ',','.join([name+':'+cn[o['kind']] for name,o in hits.items()if not name.startswith('ray')]))
 for t in tracks(q):
    name='ray'+str(t['index'])
    if name not in hits and (len(sys.argv)==1 and (t['n']<3 or t['index']>2)):continue
    v=a.get(name,{});z=b.get(name,{})
    print(' ',name,t['n'],np.round([t['z'],t['above'],t['w'],t['rms'],t['baseline'],t['contrast'],*t['xy']],2),
        v.get('kind','-'),v.get('confidence'),v.get('views'),v.get('toward'),z.get('kind','-'),len(z.get('collector_columns',[])),z.get('rack'))
for k in (sys.argv[1:] or readlist()):report(k)
