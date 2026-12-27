from foundation import *
p=ROOT/'src/footprints.py';s=p.read_text()
s=s.replace("def component(G):","def component(G,R):").replace("    def smooth(q,r,operation):","""    # A compact upward discontinuity within a hipped eave is frequently a roof fixture.
    # Reconstruct the supported envelope across the local foreground occluder only.
    if R['kind']=='hip':
        raw=G['raw'];e=raw[:,2]-structure.predict(R,raw)
        high=raw[(e>.26)&(e<1.36)]
        if len(high)>3:
            dist=cKDTree(high[:,:2]).query(G['xyz'][:,:2],k=2)[0][:,1]
            cover=(dist<.185)&(G['front']>=1)&(G['beyond']==0)&~G['taken']
            valid |= cover.reshape(h,w).astype('uint8')
    def smooth(q,r,operation):""").replace("m=component(G);","m=component(G,R);")
s=s.replace("    W0=Q.buffer","""    # Eliminate submillimetre coplanar serialization slivers before constructing
    # a street guard. Keep all original direct road cells independently.
    intrude=intrude.buffer(-.001,join_style='mitre').buffer(.001,join_style='mitre')
    W0=Q.buffer""")
p.write_text(s)
