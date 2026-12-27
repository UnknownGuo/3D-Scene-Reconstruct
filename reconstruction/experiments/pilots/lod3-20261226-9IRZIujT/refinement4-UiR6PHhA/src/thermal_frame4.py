"""Header, collector and adjustable two-sided frame across a slope or ridge."""
from physical4 import *
def heater(a,T,U,V,w,L,ground,count):
    rad=float(np.clip(.134*w,.17,.30));sill=T+V*L
    # Preserve the measured axis. Fit the supports inside the eave, without moving the barrel.
    a0=np.linspace(-.46,.46,13);lines=np.array([T+U*j*w+V*d for d in [0,L]for j in a0])
    h,_=ground.sample(lines);h=h.reshape(2,-1)
    need(np.isfinite(h).mean()>=.81,'too much overhang')
    need(np.isfinite(h[:,5:8]).all(),'no support under central load')
    sill[2]=np.nanmax(h[1])+.167
    T[2]=max(T[2],sill[2]+.34*L+rad*.43,np.nanmax(h[0])+rad+.18)
    start=T+V*(.71*rad)-Z*(.7*rad)
    sl=unit(sill-start);n=unit(np.cross(U,sl))
    if n[2]<0:n=-n
    a.rod('reservoir','enamel',T-U*w*.5,T+U*w*.5,rad)
    a.beam('collector_sill','steel',sill-U*w*.467,sill+U*w*.467,.081)
    a.evidence['leg_offsets']=[]
    for j in [-1,1]:
        p=T+U*w*.49*j
        a.rod('tank_rim','steel',p,p+U*j*.036,rad*1.025,True)
        a.rod('port','brass',p,p+U*j*.095,.035,True)
        # Try the default support first, then progressively inset on that side.
        for fraction in [.405,.36,.313,.262,.222]:
            s=U*w*fraction*j
            upper=T+s-Z*rad
            lower=sill+s-n*.06
            offsets=[np.r_[x,y,0.]for x in [-.068,.068]for y in [-.068,.068]]
            feet=np.vstack([[p+off for off in offsets] for p in (upper,lower)])
            z,_=ground.sample(feet)
            if not np.isfinite(z).all()or np.max(np.ptp(z.reshape(2,4),1))>.165:continue
            if upper[2]-ground(upper)<.026 or lower[2]-ground(lower)<.026:continue
            break
        else:raise ValueError('no stable four-foot placement')
        a.evidence['leg_offsets'].append(fraction*j)
        a.beam('rail','steel',upper,lower,.05)
        a.support(upper,ground);a.support(lower,ground)
        # The brace starts on the mast, not on the tiles. Ensure the entire strut clears a possible ridge.
        bottom=upper.copy();bottom[2]=ground(upper)+.048
        t=np.linspace(0.,1.,31)
        seg=(1-t[:,None])*bottom+t[:,None]*lower
        roof,_=ground.sample(seg)
        need(np.isfinite(roof).all(),'gap beneath brace')
        lift=max(0.,float(np.max((roof[:-1]+.041-seg[:-1,2])/(1-t[:-1]))))
        bottom[2]+=lift
        if bottom[2]>upper[2]-.048:
            # Attach a short diagonal at the rear post if the ridge passes beneath the middle.
            bottom[2]=upper[2]-.051
            tip=upper*.62+lower*.38
        else:tip=lower
        if bottom[2]>ground(bottom)+.025 and length(bottom-tip)>.11:a.beam('brace','steel',bottom,tip,.031)
    for off in np.linspace(-.425,.425,count):
        s=U*w*off
        a.rod('tube','tube',start+s,sill+s,min(.035,.39*.85*w/(count-1)),True)
    a.evidence.update(tubes_inferred=count,axis=T,pitch_deg=float(np.degrees(np.arcsin(-sl[2]))))
