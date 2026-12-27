"""Physically meaningful alternatives to narrow pockets: common open roof courts,
fitted beam endpoints and exposure along the collector orientation. Uses primary only."""
from roofstudy4 import *
from physical4 import vertices
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString,Point
from decide4 import write
def openings(d,proposal,refine=True):
    raw=d['orig'];h,w=raw.shape[:2];step=float(d['step']);mat=d['mat'];lo=d['lo']
    depth=d['z'];mask=d['mask']
    gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    high=np.isfinite(depth)&(abs(depth-d['top'])<.34)&mask
    low=np.isfinite(depth)&(depth<d['top']-.61)&mask
    valid=mask.astype('f')
    def align(index,start,end,dim,facing):
        h0=high if dim==1 else high.T
        l0=low if dim==1 else low.T
        im=gray if dim==1 else gray.T
        inside=valid if dim==1 else valid.T
        band=max(2,round(.185/step));margin=max(1,round(.58/step))
        pos=min(max(int(round(index)),0),im.shape[1]-1)
        start=max(0,int(round(start)));end=min(im.shape[0],round(end))
        best=(-np.inf,pos)
        if end-start<4:return pos
        for i in range(max(band,pos-margin),min(pos+margin+1,im.shape[1]-band)):
            inner=slice(i,i+band)if facing>0 else slice(i-band,i)
            outer=slice(i-band,i)if facing>0 else slice(i,i+band)
            m=slice(start,end)
            valid_pair=np.minimum(inside[m,inner],inside[m,outer]).mean()
            lum=np.mean(np.abs(im[m,inner].mean(1)-im[m,outer].mean(1)).clip(0,86))
            support=h0[m,outer].mean()+l0[m,inner].mean()-h0[m,inner].mean()-l0[m,outer].mean()
            score=lum*.047+support*2.05-abs(i-pos)*step*1.9+valid_pair*1.26
            if score>best[0]:best=(score,i)
        return best[1]
    out=[]
    for row in proposal['outer']:
        if row['feature']not in ('recessed_terrace','narrow_slot')or row['confidence']<52 or len(row['bbox'])!=4:continue
        x,y,b,t=np.array(row['bbox'])*[w,h,w,h]/1000.
        if min((b-x)*step,(t-y)*step)<1:continue
        if refine:
            x,b,y,t=align(x,y,t,1,1),align(b,y,t,1,-1),align(y,x,b,0,1),align(t,x,b,0,-1)
        if min((b-x)*step,(t-y)*step)<.5:continue
        xy=np.array([[x,y],[b,y],[b,t],[x,t]])*step
        out.append(Polygon((xy+lo)@mat.T))
    return sh.union_all(out)
def physical_surface(host,deck,initial,units,outline,pad,join,style):
    top=deck['top'];u,_,upper=plane_parts(host,top)
    safe=u.difference(upper).buffer(-.095,join_style=2)
    original=sh.from_geojson(initial['cut'])
    boxes=[original]
    for bank in banks(units):
        V=np.array(bank[0]['evidence']['facing_vector'])[:2];U=-left(V);R=np.stack([U,V],1)
        A=np.vstack([np.array(body(o).exterior.coords)for o in bank])@R
        a,b=np.min(A,axis=0)-[.15,.16];x,y=np.max(A,axis=0)+[.15,pad]
        boxes.append(Polygon(np.array([[a,b],[x,b],[x,y],[a,y]])@R.T))
    p=sh.union_all(boxes)
    if not outline.is_empty:
        want=outline if style=='whole'else outline.intersection(p.buffer(join+.6,join_style=2))
        p=p.union(want)
    if join>0:p=p.buffer(join,join_style=2).buffer(-join,join_style=2)
    p=sh.set_precision(p.intersection(safe),.001).simplify(.012,preserve_topology=True)
    p=sh.union_all([z for z in sh.get_parts(p)if z.area>.46 and z.intersects(original.union(sh.union_all([body(o)for o in units])))])
    need(not p.is_empty and p.is_valid and u.contains(p)and upper.disjoint(p)and p.area<u.area*.79,'boundary or raised core conflict')
    d=dict(deck,layout='connected equipment court',area=p.area,cut=sh.to_geojson(p),expansion_m=pad,bridging_m=join,profile=style)
    h1=change(host,d);surface=Surface(h1)
    for o in units:
        audit_contacts(o,surface);need(clearance(o,surface,False)>-.016,'unit cut clearance')
    return d,h1
def sun_fraction(units,deck,beams=()):
    """Geometric front-facing ray test only, not a site/time-based irradiance calculation."""
    shape=sh.from_geojson(deck['cut']);z=deck['top'];sh.prepare(shape)
    sites=[];facing=[]
    for o in units:
        t=[p for p in o['parts']if p['name']=='tube']
        if not t:continue
        for i in np.unique(np.rint(np.linspace(0,len(t)-1,4)).astype(int)):
            p=t[i];axis=np.array(p['rotation'])[:,2]
            for fraction in [-.36,-.18,.0,.18,.36]:
                sites.append(np.array(p['pos'])+axis*p['size'][2]*fraction)
                facing.append(o['evidence']['facing_vector'])
    P=np.array(sites);U=np.array(facing)[:,:2];ang={}
    for angle in [30,45,60,75]:
        L=np.clip(z-P[:,2],0.,8.)/np.tan(np.deg2rad(angle))
        end=P[:,:2]+U*L[:,None];rays=sh.linestrings(np.stack([P[:,:2],end],1))
        visible=sh.covers(shape,rays)|(L<.001)
        for beam in beams:
            b=body(beam)
            dep=beam['parts'][0]['size'][2]
            start=end-U*(dep/np.tan(np.deg2rad(angle)))
            visible &= ~sh.intersects(b,sh.linestrings(np.stack([start,end],1)))
        ang[str(angle)]=float(np.mean(visible))
    return dict(samples=len(sites),angles=ang,mean=float(np.mean(list(ang.values()))),mid=float(np.mean([ang['45'],ang['60']])))
def priors(k):
    t=D/'roofstudy'/k;file=t/'outline.json'
    receipt=load(file);need(receipt['key']==k and receipt['source']==digest(DATA/k/'primary.json')and receipt['grids']==digest(t/'grid.npz'),'wrong roof source')
    for n,h in receipt['photos'].items():need(digest(t/n)==h,'roof photo drift')
    with np.load(t/'grid.npz')as f:d=dict(f)
    return d,receipt
def challenge(k):
    dest=D/'roofstudy'/k;src=DATA/k;h=base(k);initial=stage(src);units=initial['models'];d=initial['deck']
    data,receipt=priors(k);proposal=receipt['outline']
    if not d:return
    U0=units;all_units,all_d,_=collect(Roof(src),h,[])
    options=[dict(label='original',deck=None,units=[],sky=None),dict(label='local',deck=d,units=units,sky=sun_fraction(units,d))]
    issues=[];seen=set()
    def offer(group,shape,code,pad,gap,style):
        try:
            new,H=physical_surface(h,d,d,group,shape,pad,gap,style)
            marker=(round(new['area'],3),len(group))
            if marker in seen:return
            seen.add(marker)
            new['basis_outline']=digest(dest/'outline.json')
            new['source_frames']=sorted({i for o in group for i in o['evidence']['frame_ids']})
            options.append(dict(label=code,deck=new,units=group,sky=sun_fraction(group,new)))
        except (ValueError,sh.errors.GEOSException) as e:issues.append((code,str(e)))
    grid=sh.GeometryCollection()
    if proposal['form']=='open_terrace':
        snap=openings(data,proposal,True);coarse=openings(data,proposal,False)
        for group in ([units,all_units]if len(all_units)>len(units)else [units]):
            for name,shape,pad,gap,style in [('outline',coarse,.25,.32,'whole'),('refit',snap,.25,.38,'whole'),('merged',snap,.47,.86,'whole'),
                    ('linked',snap,.71,1.15,'whole'),('islands',snap,.36,.42,'near'),('apron',grid,.79,.65,'near'),('step',grid,1.24,.66,'near')]:
                offer(group,shape,name+str(len(group)),pad,gap,style)
    cams=list(primary(src,False));before=[render(C,make(h,[]))[0]for f,C in cams]
    maps=[make(change(h,o['deck']),o['units'])for o in options[1:]]
    i,score=assess(cams,before,maps)
    for j,o in enumerate(options):
        o['level_loss']=score['cost'][j];o['near']=score['within30'][j];o['n']=len(o['units'])
    print(k,'profiles',len(options),'sky@45-60 and primary (mm cost), delta vs unedited, units',flush=True)
    for j,o in enumerate(options):
        print('  ',j,o['label'],o['n'],round(o['deck']['area'],1)if o['deck']else'-',round(100*o['sky']['mid'])if o['sky']else'-',round((o['level_loss']-options[0]['level_loss'])*1000,1))
    write(dest/'alternates.json',dict(key=k,variants=options,score=score,least_cost=i,issues=issues))
if __name__=='__main__':
    for k in (sys.argv[1:]or terraces()):
        try:challenge(k)
        except Exception as exc:
            import traceback
            print('FAILED',k,exc,traceback.format_exc());raise
