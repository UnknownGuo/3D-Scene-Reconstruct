"""Physical part vocabulary. Metric coordinates. Every prior is recorded independently."""
import numpy as np,math
Z=np.array([0.,0.,1.])
def norm(a):return np.linalg.norm(a)
def unit(a):
    if norm(a)<1e-7:raise ValueError('zero length')
    return a/norm(a)
def frame(x,y):
    x=unit(x);z=unit(np.cross(x,y));return np.stack((x,np.cross(z,x),z),axis=1)
class Assembly:
    def __init__(self,kind,evidence):
        self.kind=kind;self.evidence=evidence;self.parts=[];self.contacts=[]
    def add(self,name,material,pos,rot,size,shape='box',prior=False):
        if min(size)<=0 or not np.isfinite(size).all():raise ValueError('invalid dimension '+name)
        self.parts.append(dict(name=name,mat=material,pos=pos,rotation=rot,size=size,shape=shape,
                        source='inferred',basis='prior' if prior else 'image_fit'))
    def box(self,name,mat,p,x,y,a,b,c,prior=False):
        self.add(name,mat,p,frame(x,y),[a,b,c],prior=prior)
    def rod(self,name,mat,p,q,r,prior=False):
        z=unit(q-p);x=unit(np.cross(z,Z if abs(z[2])<.9 else np.array([1.,0.,0.])))
        self.add(name,mat,(p+q)/2,frame(x,np.cross(z,x)),[2*r,2*r,norm(q-p)],'cylinder',prior)
    def beam(self,name,mat,p,q,w,prior=True):
        z=unit(q-p);x=unit(np.cross(z,Z if abs(z[2])<.9 else np.array([1.,0.,0.])))
        self.add(name,mat,(p+q)/2,frame(x,np.cross(z,x)),[w,w,norm(q-p)],prior=prior)
    def support(self,p,ground,w=.048):
        base=p.copy();base[2]=ground(p)
        self.contacts.append([base,p])
        if p[2]<base[2]-.012:raise ValueError('support intersects roof')
        if p[2]-base[2]>.012:self.beam('stand','steel',base,p,w)
        self.box('foot','dark',base+Z*.012,np.eye(3)[0],np.eye(3)[1],w*2.8,w*2.8,.035,True)
def heater(a,T,U,V,w,length,ground,count):
    # Axis T is the cylinder centre, V points down the collector in plan.
    U=unit(U);V=unit(V);rad=np.clip(.134*w,.17,.30)
    b=T+V*length;b[2]=max(ground(b+j*U*w) for j in [-.4,0,.4])+.155
    T[2]=max(T[2],b[2]+.34*length+rad*.43,max(ground(T+j*U*w) for j in [-.4,0,.4])+rad+.18)
    start=T+V*(.71*rad)-Z*(.7*rad)
    v=unit(b-start);n=unit(np.cross(U,v))
    if n[2]<0:n=-n
    a.rod('reservoir','enamel',T-U*w*.5,T+U*w*.5,rad)
    for j in [-1,1]:
        p=T+U*w*.49*j
        a.rod('tank_rim','steel',p,p+U*j*.036,rad*1.025,True)
        a.rod('port','brass',p,p+U*j*.095,.035,True)
        s=U*w*.405*j
        h=T+s-Z*rad
        lo=b+s-n*.06
        a.beam('rail','steel',h,lo,.05)
        a.support(h,ground);a.support(lo,ground)
        bottom=h.copy();bottom[2]=ground(h)+.012
        if norm(bottom-lo)>.1:a.beam('brace','steel',bottom,lo,.031)
    a.beam('collector_sill','steel',b-U*w*.467,b+U*w*.467,.081)
    for off in np.linspace(-.425,.425,count):
        s=U*w*off
        a.rod('tube','tube',start+s,b+s,min(.035,.39*.85*w/(count-1)),True)
    a.evidence.update(tubes_inferred=count,axis=T)
def panels(a,center,U,V,w,l,cols,rows,ground,mask=None):
    center=center.copy()
    samples=[center+U*x+V*y for x in np.linspace(-w*.425,w*.425,11) for y in np.linspace(-l*.32,l*.32,5)]
    if mask is None:mask=np.ones((rows,cols),bool)
    if mask.shape!=(rows,cols) or not mask.any():raise ValueError('invalid array mask')
    heights=np.array([ground(p) for p in samples])
    coef=np.linalg.lstsq(np.array([p[:2]-center[:2] for p in samples]),heights-heights.mean(),rcond=None)[0]
    if norm(coef)>1:raise ValueError('implausible support plane')
    u=U+Z*(U[:2]@coef);v=V+Z*(V[:2]@coef);n=unit(np.cross(u,v));n*=np.sign(n[2])
    center[2]=max(ground(p)-(p[:2]-center[:2])@coef for p in samples)+.14
    # Orthogonal local frames make the modules reusable and editable.
    X=unit(u);Y=unit(v-X*(v@X));dx=w*norm(u)/cols;dy=l*norm(v)/rows
    for j in range(rows):
        for i in range(cols):
            if not mask[j,i]:continue
            pos=center+X*((i-(cols-1)/2)*dx)+Y*((j-(rows-1)/2)*dy)
            a.box('module_rim','aluminium',pos,X,Y,dx-.012,dy-.012,.045)
            a.box('cell_laminate','pv',pos+n*.025,X,Y,dx-.052,dy-.052,.009)
            for k in range(1,6):
                a.box('cell_grid','grid',pos+n*.030+X*dx*(k/6-.5),X,Y,.004,dy-.053,.002,True)
            for k in range(1,10):
                a.box('cell_grid','grid',pos+n*.030+Y*dy*(k/10-.5),X,Y,dx-.053,.004,.002,True)
        bounds=np.flatnonzero(np.diff(np.r_[0,mask[j],0]))
        for lo,hi in zip(bounds[::2],bounds[1::2]):
            length=int(hi-lo)
            rail=center+X*((lo+hi-cols)*.5*dx)+Y*((j-(rows-1)/2)*dy)-n*.047
            def probes(yoff):
                p=rail+Y*yoff*dy
                return p,[p+q*X*length*dx for q in np.linspace(-.45,.45,max(2,math.ceil(length/2)+1))]
            # A narrow eave may overhang. Move the pair of rails toward
            # continuous roof inside that row. Never fabricate a host surface.
            for offsets in ((-.22,.22),(-.34,.04),(-.04,.34),(-.39,-.06),(.06,.39)):
                tests=[probes(yoff) for yoff in offsets]
                try:
                    if not all(pt[2]-ground(pt)>.018 for _,feet in tests for pt in feet):continue
                except ValueError:continue
                break
            else:raise ValueError('no safe rail pair within module row')
            a.evidence.setdefault('rails',[]).append([j,int(lo),int(hi),list(offsets)])
            for p,feet in tests:
                a.beam('racking','steel',p-X*dx*(length/2-.04),p+X*dx*(length/2-.04),.052)
                for pt in feet:a.support(pt,ground,.044)
    a.evidence.update(cols=cols,rows=rows,plane_gradient=coef,occupied=mask.astype(int),modules=int(mask.sum()))
def window(a,p,q,height,normal,count,door=False):
    # Frame projects past the host plane. Recess is relative to the outer frame.
    X=unit(q-p);N=unit(normal);Y=unit(np.cross(N,X));Y=Y if Y[2]>0 else -Y
    w=norm(q-p);h=height;b=min(.083,.083*w/count,.092*h)
    def place(name,col,x,y,z,dx,dy,dz,infer=False):
        a.box(name,col,p+x*X+y*Y+z*N,X,Y,dx,dy,dz,infer)
    for yy in [b/2,h-b/2]:
        place('outer_rail','aluminium',w/2,yy,.057,w,b,.11)
    for i in range(count+1):
        x=b/2+(w-b)*i/count
        place('mullion','aluminium',x,h*.5,.057,b,h-2*b,.11)
        place('gasket','dark',x,h*.5,.115,b*.35,h-2*b,.009,True)
    for i in range(count):
        x=b/2+(w-b)*(i+.5)/count
        place('door_leaf' if door else 'glazing','wood' if door else 'glass',x,h*.5,.025,(w-b)/count-b,h-2*b,.025)
        if door:place('handle','steel',x+.29*(w-b)/count,.47*h,.08,.026,.21,.06,True)
    place('sill','steel',w/2,-.016,.085,w+.065,.04,.17,True)
def machine(a,C,U,V,w,h,height,ground):
    g=a.kind
    corners=[C+U*i*w+V*j*h for i in (-.38,.38) for j in (-.38,.38)]
    low=max(ground(p) for p in corners)+.1;C=C.copy();C[2]=low
    length=max(.19,height-low)
    if g in ('tank','vent'):
        rad=min(w,h)*.46
        a.rod('reservoir' if g=='tank' else 'stack','enamel' if g=='tank' else 'steel',C,C+Z*length,rad)
        a.rod('cap','dark',C+Z*length,C+Z*(length+.05),rad*1.05,True)
        a.box('plinth','steel',C-Z*.035,U,V,rad*2.07,rad*2.07,.07,True)
        for i in [-1,1]:
            for j in [-1,1]:a.support(C+U*i*rad*.65+V*j*rad*.65-Z*.065,ground)
        return
    if g=='duct':
        length=min(length,min(w,h)*1.05)
        C[2]=max(low,height-length)
    a.box('casing','metal' if g=='hvac' else 'enamel',C+Z*length*.5,U,V,w,h,length)
    for p in corners:
        p[2]=C[2];a.support(p,ground)
    if g=='hvac':
        rad=min(w,h)*.374;top=C+Z*length
        a.rod('fan_ring','dark',top,top+Z*.028,rad,True)
        a.rod('hub','steel',top+.028*Z,top+Z*.044,rad*.2,True)
        for i in range(8):
            ang=i*math.pi/4;d=math.cos(ang)*U+math.sin(ang)*V
            a.beam('fan_guard','steel',top+.035*Z,top+.035*Z+d*rad,.013)
        for i in np.linspace(.2,.82,6):
            a.box('louver','dark',C+V*(h*.5+.004)+Z*length*i,U,V,w*.8,.008,.018,True)
    if g=='duct':
        for i in np.linspace(-.39,.39,max(2,int(max(w,h)/1.5))):
            a.box('coupling','steel',C+Z*length*.5+(U*w if w>h else V*h)*i,U,V,.038 if w>h else w+.022,h+.022 if w>h else .038,length+.022,True)
