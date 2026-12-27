from foundation import *
def edit(name,subs):
 p=ROOT/'src'/name;s=p.read_text()
 for a,b in subs:
    need(s.count(a)==1,(name,a));s=s.replace(a,b)
 p.write_text(s)
edit('bays.py',[("def relief_rows(T,pr,x,z,rr,valid,cross_range,cols,high,period,troughs,verbose=False):","def relief_rows(T,pr,x,z,rr,valid,cross_range,cols,high,period,troughs,verbose=False,separate=False):"),
("    rows=bands(v,rr>(.54 if high else .20),","    raised=rr>(.54 if high else .20)\n    if separate:raised &= rr<.76\n    rows=bands(v,raised,"),
("        else:\n            use=scan;va=v","        else:\n            use=scan;va=v\n            if separate:use=use&(rr<.76)"),
("        lo,hi=cand[0],cand[-1]","""        lo,hi=cand[0],cand[-1]
        if separate:
            # Low skylights terminate at a trough even if a higher cross-running object
            # causes noncontiguous residual peaks inside the same scan.
            groups=np.split(cand,np.flatnonzero(np.diff(cand)>1)+1)
            main=min(groups,key=lambda idx:abs(np.median(ax[idx])-.5*(l+h)))
            if len(main)<7:continue
            lo,hi=main[0],main[-1]"""),
("    # Infer the rim width","""    def conflicts(Q):
        return any(min(a['x'][1],b['x'][1])-max(a['x'][0],b['x'][0])>1.e-4 and
            min(a['y'][1],b['y'][1])-max(a['y'][0],b['y'][0])>1.e-4 for i,a in enumerate(Q)for b in Q[:i])
    if conflicts(low+hyp2):
        R['overlapping_strips_before']=[[t['col'],t['y'],t['support']]for t in low+hyp2]
        low,hyp2=relief_rows(T,R,uv,z,rr,valid,(v>tr[-1]+.2*period)|(v<tr[0]-.2*period),cols,False,period,tr,verbose,True)
        need(not conflicts(low+hyp2),'repeated strip conflict')
    # Infer the rim width""")])
edit('meshcraft.py',[("def wall_parts(case,base):","""def slide_intermediate(v,f,ring,base):
    # In a former flat extrusion the middle construction rings are arbitrary. Adjust
    # only those whose every incident triangle is vertical. Ground and caps are frozen.
    old=v.copy();rest=np.ones(len(v),bool);rest[ring]=False
    tri=v[f].astype(float)
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    # A perimeter vertex on the lower terrain boundary is immutable even when the seam
    # was rounded to float coordinates. Protect every vertex touching the bottom faces.
    keep=np.unique(f[normal[:,2]<-1.e-8])
    if not len(keep):raise ValueError('no supported wall foot')
    threshold=float(v[keep,2].max())+.035
    movable=rest&(v[:,2]>threshold)
    need(threshold+.025<base,'observed floor reaches proposed eave')
    if movable.any():
        hi=float(v[movable,2].max())
        if hi>=base-.005:
            v[movable,2]=threshold+(v[movable,2]-threshold)*(base-threshold-.02)/(hi-threshold)
    need(np.array_equal(v[keep],old[keep])and np.array_equal(v[:,:2],old[:,:2]),'footprint movement')
    return v
def wall_parts(case,base):"""),
("        need(v[np.setdiff1d(np.arange(len(v)),ring),2].max()<base-1.e-4,'wall loop too low')","""        rest=np.setdiff1d(np.arange(len(v)),ring)
        if v[rest,2].max()>=base-1.e-4 and case.get('movable_intermediate',False):
            v=slide_intermediate(v,f,ring,base)
        need(v[rest,2].max()<base-1.e-4,'wall loop too low')""")])
