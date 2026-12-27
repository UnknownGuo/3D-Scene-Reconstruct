from foundation import *
p=ROOT/'src/meshcraft.py';s=p.read_text().replace("def slide_intermediate(v,f,ring,base):","def slide_intermediate(v,f,ring,base,lower):")
a=s.index("    keep=np.unique(f[normal");b=s.index('    movable=',a)
s=s[:a]+"""    side=normal[:,2]/np.maximum(np.linalg.norm(normal,axis=1),1e-16)
    keep=np.unique(f[side<-.05])
    if not len(keep):raise ValueError('no supported wall foot')
    # All joins and lower shell vertices are immutable through their actual highest z.
    threshold=max(float(v[keep,2].max()),lower)+.012
    keep=np.union1d(keep,np.flatnonzero(v[:,2]<=threshold))
"""+s[b:]
s=s.replace("            v=slide_intermediate(v,f,ring,base)","""            joins=np.load(G/'buildings.npz')
            foot=joins.get('ring_'+case['target'],None)
            z0=case['base'] if suffix=='.core' or foot is None else max(case['base'],float(foot[:,2].max()))
            v=slide_intermediate(v,f,ring,base,z0)""")
p.write_text(s)
