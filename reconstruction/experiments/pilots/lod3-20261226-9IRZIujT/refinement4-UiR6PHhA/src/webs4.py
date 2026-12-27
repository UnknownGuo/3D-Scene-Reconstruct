"""Conservative upper members on spans supported by at least three cameras.
Model only the visible cap. Full-depth partition vs beam section remains undetermined."""
from spans4 import *
def structural(row,d,g,k,index):
    need(len(row['cameras'])>=3 and row['baseline']>.23,'insufficient baseline')
    need(row['score']>=34 and row['score']>row['other_levels'],'ambiguous vertical level')
    z=d['top'];shape=sh.from_geojson(d['cut'])
    center=np.array(row['center']);V=g['mat'][:,1];U=g['mat'][:,0];s=row['span']
    line=LineString([center-V*14,center+V*14])
    allowed=[t for t in sh.get_parts(line.intersection(shape)) if t.geom_type=='LineString' and t.distance(Point(center))<.06]
    need(len(allowed)==1,'inconsistent boundaries')
    L=allowed[0];p,q=np.asarray(L.coords)[[0,-1]]
    need(1.4<L.length<min(8.65,s*1.73)and L.length>s*.62,'unsupported reach')
    width=float(np.clip(row['thickness'],.12,.31));height=float(np.clip(1.46*width,.24,.45))
    ev=dict(phase='upper_grid',frame_ids=row['cameras'],contrast=row['score'],lower_plane_score=row['other_levels'],
            grid_evidence=row,level=z,seats=[p,q],height_source='architectural_prior',function='upper member only, depth of wall below unresolved')
    a=Mounted('roof_beam',ev)
    a.box('lintel','concrete',np.r_[(p+q)*.5,z-height*.5],np.r_[V,0.],np.r_[U,0.],L.length,width,height)
    o=to_object(a,'upper_beam_on_two_edges','crosspiece'+str(index),115.)
    support_ok(o,d)
    return o
def complete(k):
    q=DATA/k;dest=D/'roofstudy'/k
    result=load(q/'physical_deck.json');d=result['deck']
    grid,proof=priors(k);ledger=load(dest/'crossings.json')
    need(ledger['sky']==result['survey']==digest(dest/'outline.json'),'unrelated span')
    shape=sh.from_geojson(d['cut'])
    groups=result['models'];units=[o for o in groups if o['kind']=='solar_thermal']
    members=[o for o in groups if o['kind']=='roof_beam']
    failures=[];beam=[]
    for i,row in enumerate(ledger['rows']):
        try:
            o=structural(row,d,grid,k,i);p=body(o)
            need(not any(conflict(p,body(other),.009)and not compatible(o,other)for other in groups+beam),'body conflict')
            beam.append(o)
        except ValueError as e:failures.append([i,str(e)])
    if beam:
        h=base(k);H=change(h,d);previous=stage(q)
        reference=make(change(h,previous['deck']),previous['models'])
        tests=[reference,make(H,groups),make(H,groups+beam)]
        # All columns of the depth comparison have the same valid camera/pixel mask.
        cams=list(primary(q,False));before=[render(C,make(h,[]))[0]for _,C in cams]
        best,stats=assess(cams,before,tests);sky=sun_fraction(units,d,members+beam)
        print(k,'proposed',[(o['candidate'],round(o['parts'][0]['size'][0],2))for o in beam], 'cost',np.round(stats['cost'],4),'sky',round(sky['mid'],2))
        result['spanning_score']=stats
        if stats['cost'][3]<min(stats['cost'][0],stats['cost'][1])and sky['mid']>=result['previous_sky']['mid']:
            groups.extend(beam);result['after_sky']=sky
        else:failures.append(['all','loss or shading regression'])
    result.update(crossings=digest(dest/'crossings.json'),span_issues=failures,span_provenance='primary-only high-plane contrast checked against 3 lower planes')
    write(q/'court.json',result)
    print(k,'assembled',Counter(x['kind']for x in groups),'failures',Counter(o[1]for o in failures))
if __name__=='__main__':
    for k in sys.argv[1:]or terraces():complete(k)
