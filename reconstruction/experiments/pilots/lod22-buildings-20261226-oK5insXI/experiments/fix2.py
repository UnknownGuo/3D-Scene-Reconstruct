from foundation import *
p=ROOT/'src/plane_mesh.py';s=p.read_text()
s=s.replace("    for i,y in enumerate(anchors):","""    # Breaks in roof slope cannot be bridged by one long diagonal. A second perimeter
    # at constant height isolates every vertical segment before changing vertex count.
    M=V.copy();M[:,2]=zbase+.025
    for a,b in E:s.panel(V[b],V[a],M[a],M[b],900)
    for i,y in enumerate(anchors):""").replace("s.put([V[b],V[x],base[i-1]],900)","s.put([M[b],M[x],base[i-1]],900)").replace("s.put([base[i-1],base[i],V[y]],900)","s.put([base[i-1],base[i],M[y]],900)")
p.write_text(s)
p=ROOT/'src/audit.py';s=p.read_text().replace('from meshcraft import solid','from meshcraft import solid,wall_loop,edges,remove_lid')
start=s.index("        # The lower");end=s.index("    q=load('native_qa",start)
s=s[:start]+"""        # Compare every original retained triangle, including those with a non-horizontal
        # eave. A global height threshold would misclassify sloping eave vertices as feet.
        name=k+('.core'if i==1 else '.wall')
        v0,f0=part(old,k+'.core');e0=v0[wall_loop(v0,f0)]
        va,fa=part(old,name);vb,fb=part(new,name)
        if not len(edges(fa)):fa=remove_lid(va,fa,e0)
        ra=wall_loop(va,fa);rb=wall_loop(vb,fb)
        need(set(map(tuple,va[ra]))==set(map(tuple,e0)),'display or EM eave mapping changed')
        need(set(map(tuple,va[ra,:2]))==set(map(tuple,vb[rb,:2])),'wall XY moved')
        x=va[fa];y=vb[fb]
        changed=np.isin(fa,ra);tracked=np.isin(fb,rb)
        need(np.array_equal(changed,tracked) and np.array_equal(x[:,:,:2],y[:,:,:2]),'wall topology or XY drift')
        need(np.array_equal(x[~changed],y[~tracked]),'wall foot, opening or joint drift')
        after[a]['lower_unchanged_faces']=int(np.sum(~changed.any(1)))
        after[a]['all_wall_corners_checked']=int(changed.size)
        after[a]['wall_eave_z_changes']=int(np.sum(changed))
"""+s[end:]
p.write_text(s)
p=ROOT/'src/structure.py';s=p.read_text().replace("width=np.clip(np.min(u[b])-np.max(u[a]),.145,.32)","""# A transition is an approximation between neighbouring supported elevations.
            # Stay within the same continuous envelope used by the coarse slope check.
            du,dv=np.array(R['planes'])[i,:2]@np.array(T['R'])
            max_change=max(.20,np.sqrt(max(.02,.86**2-dv**2))-abs(du))
            width=max(.145,np.clip(np.min(u[b])-np.max(u[a]),.145,.32),abs(piece(a)[1]-piece(b)[1])/max_change)""").replace("transition bounded by sample spacing, not a measured wall thickness","interpolated transition from sampling resolution and continuous slope bound, not survey thickness")
p.write_text(s)
for case in ['home','village','tower']:
 f=ROOT/'runs'/case
 dest=ROOT/'experiments'/('first_'+case)
 dest.mkdir(exist_ok=True)
 for name in ('cv.json','shape.json','depth.json','shell_qa.json','fit.json'):
    if (f/name).exists():shutil.copyfile(f/name,dest/name)
