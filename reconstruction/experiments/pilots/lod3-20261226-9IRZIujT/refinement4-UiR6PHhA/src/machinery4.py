"""Competing physical types on primary depth islands. Split fans from complete cases;
infer unseen brackets and louvres separately from the footprint and height evidence."""
from equipment4 import *
from heat4 import decline
from parts import machine
from collections import defaultdict
from pathlib import Path
def volume_decisions(q,require_complete=True):
    out={};file=q/'volumes.json'
    if not file.exists()and not require_complete:return out
    pages=load(file)
    need(pages['source']==digest(q/'equipment.json'),'stale volume crops')
    for t in pages['pages']:
        n=q/t['file'];need(t['sha']==digest(n),'volume photo changed')
        jf=n.with_suffix('.json')
        if not jf.exists()and not require_complete:continue
        reply=load(jf)['findings']
        for tag in t['tags']:
            group=[o for o in reply if o['id']==tag['id']]
            if len(group)!=1:
                corrected=n.with_name(n.stem+'_row'+str(tag['id'])+'.json')
                if corrected.is_file():
                    index=t['tags'].index(tag)
                    img=np.split(cv2.imread(str(n)),len(t['tags']))[index]
                    need(np.array_equal(img,cv2.imread(str(corrected.with_suffix('.png')))),'retry changed image')
                    group=[o for o in load(corrected)['findings']if o['id']==tag['id']]
            if len(group)!=1:
                need(not require_complete,'incomplete volume verification')
                continue
            a=group[0];columns=tag['display']
            ids=sorted(set(columns[i-1]for i in a['visible_in']if 1<=i<=len(columns)))
            obs=tag['observations']
            near=[o['frame']for o in obs if o['depth']is not None and abs(o['depth'])<.43]
            out[tag['id']]=dict(a,frames=ids,depth_agreement=near,image=t['file'],display=columns)
    return out
def alternatives(m,v):
    """Compare context, local verifier and object shape, penalizing unsafe conversions."""
    tally=defaultdict(float);proof=defaultdict(set)
    for o in m['hints']:
        src=o['src']
        if src.startswith('old'):continue
        scope=src.split('_')[0].rstrip('0123456789')
        a=o['kind']
        if scope in proof[a]:continue
        w={'probe':.93,'discover':.68,'second':.5,'roof':.51}.get(scope,.31)
        tally[a]+=w*float(np.clip(o['confidence']/100,0,1))
        proof[a].add(scope)
    if v:
        main=v['kind'];confidence=v['confidence']/100
        tally[main]+=confidence*(2.1 if len(v['frames'])>=2 else 1.26)
        if v['feature']=='fan':tally['hvac']+=.72
        if v['feature']=='tube_bank':tally['solar_thermal']+=.51
        if v['feature']=='circular_cap':tally['vent']+=.22
        if v['feature']=='rectangular_flue':tally['chimney']+=.23
    return dict(sorted(tally.items(),key=lambda o:-o[1])),proof
def choose_type(m,v):
    scores,proof=alternatives(m,v)
    need(v and scores,'no localized classification')
    k=next(iter(scores));w,h=m['sz'];height=m['height'];aspect=w/h
    need(len(v['frames'])>=1 and m['nmedian']>=2,'one depth only or absent')
    need(v['confidence']>=60,'unresolved type')
    need(k in ('hvac','vent','chimney','tank','duct'),'not a mechanical unit or unresolved')
    need(k==v['kind'] or (k=='hvac' and v['feature']=='fan'),'competing interpretations')
    need(len(v['frames'])>=2 or (v['confidence']>=79 and len(proof[k])>=1 and len(v['depth_agreement'])>=1),'no second support')
    need(m['spread']<max(.45,height*.73) and m['fill']>.44,'nonuniform top')
    need(.13<height<4.5 and min(w,h)>.18 and m['area']>=.054,'thin fragment')
    if k=='tank':
        need(v['feature']=='upright_cylinder'and v['shape']=='round'and v['confidence']>=82 and len(v['frames'])>=2,'tank lacks recognizable side and top')
        need(.52<min(w,h)and aspect<1.33 and .55<height/h<3.32 and m['fill']>.56 and len(v['depth_agreement'])>=1,'not an isolated upright cylinder')
    elif k=='duct':need(1.39<aspect<9.5 and w>1 and h<2.65 and v['confidence']>=68,'uncertain duct')
    elif k=='vent':
        need(max(w,h)<2.23 and aspect<2.28 and v['confidence']>=65,'vent size or type')
        need(m['fill']>.53 or v['feature']=='circular_cap','incomplete cap')
    elif k=='hvac':
        need(.34<h and w<6.55 and aspect<5.4 and height<3.6 and m['fill']>.50,'implausible HVAC')
        need((v['feature']=='fan'and v['confidence']>=66)or(v['confidence']>=77 and proof[k]and v['feature']=='metal_case'),'unresolved case')
    elif k=='chimney':
        need(height>.32 and h<2.42 and aspect<3.2 and v['confidence']>=68 and (len(proof[k])or v['confidence']>=82),'uncertain chimney')
    return k,scores
def hvac(a,pos,U,V,w,h,top,ground,v):
    x=pos.copy();test=[x+U*i*w+V*j*h for i in [-.41,.41]for j in [-.39,.39]]
    level=max(ground(p)for p in test)+.094
    x[2]=level;height=top-level
    need(height>.15 and height<3.35,'case height')
    a.box('casing','metal',x+Z*height*.5,U,V,w,h,height)
    for p in test:
        p[2]=level;a.support(p,ground,min(.052,min(w,h)*.105))
    for u in np.linspace(-.46,.46,max(3,min(9,round(w/.38)))):
        a.box('louver','dark',x+U*w*u+V*(h*.5+.004)+Z*(height*.48),U,V,.018,.008,.69*height,True)
    # The count refers to openings on one casing. Do not turn every rotor into a separate object.
    nx,ny=v['fans_along'],v['fans_across']
    if v['feature']=='fan':
        nx=max(1,min(int(nx),6));ny=max(1,min(int(ny),4))
        if nx<ny and h<.8*w:nx,ny=ny,nx
        if w/nx<.237 or h/ny<.237 or nx*ny>12:nx,ny=1,1
        R=min(w/nx,h/ny)*.385
        for j in range(ny):
            for i in range(nx):
                y=x+Z*height+U*w*((i+.5)/nx-.5)+V*h*((j+.5)/ny-.5)
                a.rod('fan_ring','dark',y,y+Z*.023,R)
                a.rod('hub','steel',y+Z*.023,y+Z*.04,R*.195,True)
                for k in range(8):
                    phi=k*np.pi*.25;d=math.cos(phi)*U+math.sin(phi)*V
                    a.beam('fan_guard','steel',y+Z*.032,y+Z*.032+R*d,min(.013,.069*R))
                for k in range(3):
                    d=math.cos(k*np.pi/3)*U+math.sin(k*np.pi/3)*V
                    a.beam('fan_bar','steel',y+Z*.046-d*R*.94,y+Z*.046+d*R*.94,.009)
    else:nx=ny=0
    a.evidence['rotor_grid']=[nx,ny]
def stack(a,x,U,V,w,h,top,ground,k,v):
    if k=='tank':return add_vertical(a,x,U,V,w,h,top,ground)
    if k=='duct' or (k=='vent' and v['shape']=='round'):
        return machine(a,x,U,V,w,h,top,ground)
    points=[x+i*w*U+j*h*V for i in [-.33,.33]for j in [-.33,.33]]
    floor=max(ground(o)for o in points)
    x=x.copy();x[2]=floor+.053;H=top-x[2]
    need(H>.148,'low or unresolved shaft')
    a.box('flue','metal'if k=='chimney'else'steel',x+Z*(H*.5),U,V,w,h,H)
    for p in points:
        p[2]=x[2];a.support(p,ground,min(.036,min(w,h)*.081))
    a.box('cap','steel',x+Z*(H+.02),U,V,w+.036,h+.036,.04,True)
    if k=='chimney':
        a.box('opening','dark',x+Z*(H+.045),U,V,w*.64,h*.64,.011,True)
    else:
        for j in np.linspace(.51,.83,4):
            a.box('louver','dark',x+V*(h*.5+.003)+Z*j*H,U,V,w*.88,.007,min(.021,H*.061),True)
def make(r,t,m,v,surface,k,scores,localize=True,partial=False):
    # Account for systematic dilation from the depth backprojection.
    xy=np.array(t['xy']);U=worlddir(r,np.asarray(t['u']));V=worlddir(r,left(np.array(t['u'])))
    w,h=np.maximum(.163,np.asarray(t['sz'])-r.s*1.25)
    C=r.xyz(xy,t['z']);H=t['z']-surface(C)
    need(.182<H<4.34 and abs(H-t['height'])<.61,'different roof under island')
    n=int(np.clip(v['distinct_units'],1,5))
    axis=v['arranged']
    if k=='hvac'and axis=='unknown'and n>1 and w/h>n*.77:axis='along'
    if k!='hvac' or axis not in ('along','across')or v['confidence']<78:n=1
    dx,dy=(n,1)if axis=='along'else(1,n)
    if min(w/dx,h/dy)<.49:dx=dy=1;n=1
    rotors=None
    case=dict(v)
    if n>1 and v['feature']=='fan':
        # Counting on several boxes is ambiguous. One opening per near-square case.
        case['fans_along']=max(1,round(v['fans_along']/dx))
        case['fans_across']=max(1,round(v['fans_across']/dy))
        if .61<(w/dx)/(h/dy)<1.52:
            case['fans_along']=case['fans_across']=1
        if dx==n and localize:
            from fan4 import fit
            rotors=fit(r,t,n)
            if rotors:
                rotors.pop('debug')
                if rotors['adopt']:
                    du,dv=rotors['center_delta'];phi=rotors['theta']
                    C=C+U*du+V*dv
                    U,V=U*math.cos(phi)+V*math.sin(phi),V*math.cos(phi)-U*math.sin(phi)
    out=[];unbuilt=[]
    for i in range(n):
        pitch=rotors['pitch'] if rotors and rotors['adopt'] else w/dx
        c=C+U*pitch*(i%dx-(dx-1)/2)+V*h*((i//dx+.5)/dy-.5)
        ev=dict(phase='equipment_island',frame_ids=sorted(set(v['frames']+v['depth_agreement'])),local=v,choices=scores,physical_anchor='MVS connected island',
                search_id=m['id'],roi=t['rect'],extent=t['sz'],level=t['level'],fill=t['fill'],top=t['z'],height=H,source_proposals=m['hints'],
                island_index=i,instances=n,semantic_inference=True)
        a=Mounted(k,ev);b=w/dx-(.036 if dx>1 else 0);d=h/dy-(.036 if dy>1 else 0)
        if rotors:
            ev['rotor_fit']=rotors
            if rotors['adopt']:
                ev['frame_ids']=sorted(set(ev['frame_ids']+rotors['frames']))
                b=np.clip(.37*b+.63*pitch*.81,.62*pitch,.915*pitch)
                d=np.clip(d,.65*b,1.35*b)
        try:
            if k=='hvac':hvac(a,c,U,V,b,d,t['z'],surface,case)
            else:stack(a,c,U,V,b,d,t['z'],surface,k,v)
            quality='multi_camera_volume'if len(v['frames'])>=2 else'single_identification'
            obj=to_object(a,quality,'mach%d_%d'%(m['id'],i),97+v['confidence']*.23+min(3,len(v['frames']))+min(3,len(m['hints'])))
            ev['max_contact_gap']=audit_contacts(obj,surface)
            ev['clearance']=clearance(obj,surface)
            need(ev['clearance']>-.014,'unit intersects supporting plane')
            need(max(p[1][2]-p[0][2]for p in a.contacts)<(1.88 if k=='duct'else .82),'excessive pedestal')
            out.append(obj)
        except ValueError as reason:
            if not partial or n<2:raise
            unbuilt.append([i,str(reason)])
    if unbuilt:
        need(out,'no independent support')
        for o in out:o['evidence']['unbuilt_siblings']=unbuilt
    return out
def collect_machines(r,surface,denied,complete=True):
    decisions=volume_decisions(r.q,complete);proposed=[]
    for m in load(r.q/'equipment.json')['candidates']:
        if not m['ask']:continue
        v=decisions.get(m['id'],{})
        try:
            k,scores=choose_type(m,v)
            errors=[]
            for t in [m]+m['other_levels']:
                if t is not m and (t['area']/m['area']<.51 or abs(t['z']-m['z'])>.24):continue
                try:
                    try:boxes=make(r,t,m,v,surface,k,scores)
                    except ValueError as e:
                        if not(k=='hvac'and v['feature']=='fan'and v['distinct_units']>1):raise
                        errors.append('localization: '+str(e))
                        try:boxes=make(r,t,m,v,surface,k,scores,False)
                        except ValueError as fallback_error:
                            errors.append('fallback: '+str(fallback_error))
                            boxes=make(r,t,m,v,surface,k,scores,True,True)
                    if errors:
                        for o in boxes:o['evidence'].update(retry=errors)
                    proposed.extend(boxes);break
                except ValueError as e:errors.append(str(e))
            else:raise ValueError('|'.join(sorted(set(errors))))
        except ValueError as e:decline(denied,'mach'+str(m['id']),e,dict(local=v,scores=alternatives(m,v)[0]))
    return proposed,decisions
if __name__=='__main__':
    from bases4 import base
    for k in sys.argv[1:]:
        q=DATA/k;r=Roof(q);s=Surface(base(k));deny=[]
        items,vs=collect_machines(r,s,deny,False)
        print(k,len(vs),Counter(x['kind']for x in items),Counter(x['reason']for x in deny))
