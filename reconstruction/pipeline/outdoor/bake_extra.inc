def texture_cameras(ev,max_count=26):
    """Include partially clipped oblique views for facades, while protecting the comparison pictures."""
    current=[dict(r) for r in ev.model]
    seen=set(ev.views);r=ev.rec
    poly=ev.poly;coords=sh.get_coordinates(poly)
    mid=np.r_[r['center'],(r['top']+r['bottom'])*.5]
    pts=np.concatenate([np.c_[coords,np.full(len(coords),z)] for z in [r['top'],mid[2],r['bottom']]])
    more=[]
    for name,cam in ev.q.fs.items():
        if name in seen:continue
        f=local(cam,ev.q.o);w,h=f[-2:];d=norm(f[2]-mid);proj=camera_xyz(pts,f)
        good=(proj[:,0]>=2)&(proj[:,0]<w-2)&(proj[:,1]>=2)&(proj[:,1]<h-2)&(proj[:,2]>0)
        if good.mean()<.12 or d[2]<-.08:continue
        sc=.5*max(.5,1-d[2])*f[3][0,0]/np.linalg.norm(f[2]-mid)*good.mean()
        more.append(dict(name=name,score=sc,orientation=d,partial=True,roof_in_frame=.85))
    selected,_=select_views(more,2*max_count)
    extra=[r for r in selected if r['name'] not in seen][:max(0,max_count-len(current))]
    return current+extra
