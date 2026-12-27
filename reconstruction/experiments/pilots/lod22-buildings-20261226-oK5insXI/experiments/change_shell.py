from pathlib import Path
p=Path('src/meshcraft.py');s=p.read_text()
s=s.replace("    plan=load('plan.json');arr=np.load('plan.npz');parts={};W=None","    G=src(case['coarse']);plan=load(G/'plan.json');arr=np.load(G/'plan.npz');parts={};W=None")
a=s.index("            # Remove the hidden")
b=s.index("        v,f=compact(v,f)",a)
s=s[:a]+"""            # Remove only the lid bounded by the exact original EM eave. A display skirt may
            # itself contain upward tilted faces. They are never globally dropped.
            f=remove_lid(v,f,oldtop)
"""+s[b:]
s=s.replace("        ring=wall_loop(v,f);v[ring,2]=base","        ring=wall_loop(v,f)\n        if suffix=='.core':oldtop=v[ring].copy()\n        v[ring,2]=base")
s=s.replace('def wall_parts(case,base):','''def remove_lid(v,f,oldtop):
    delta,match=cKDTree(v).query(oldtop)
    need(np.all(delta==0),'no exact display to EM eave mapping')
    lookup={(int(a),int(b)):j for j,t in enumerate(f)for a,b in zip(t,np.roll(t,-1))}
    stop={(int(a),int(b))for a,b in zip(match,np.roll(match,-1))}
    seen=set();queue=[lookup[e] for e in stop]
    while queue:
        j=queue.pop()
        if j in seen:continue
        seen.add(j)
        for a,b in zip(f[j],np.roll(f[j],-1)):
            if (int(a),int(b)) not in stop:queue.append(lookup[int(b),int(a)])
    keep=~np.isin(np.arange(len(f)),list(seen))
    need(upward(v[f[~keep]].astype(float)).all(),'unexpected non-roof removal')
    need(set(edges(f[keep]).ravel())==set(match),'lid exposes a different boundary')
    return f[keep]
def wall_parts(case,base):''')
s=s.replace("    else:raise ValueError(R['kind'])","""    elif R['kind'] in {'deck','shed','hip','gable'}:
        from structure import predict
        from plane_mesh import build
        zbase=float(np.min(predict(R,sh.get_coordinates(P)))-.125)
        builder=build
    else:raise ValueError(R['kind'])""")
p.write_text(s)
