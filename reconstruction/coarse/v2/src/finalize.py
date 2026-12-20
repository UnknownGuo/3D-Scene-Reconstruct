"""Merge closed-body, road and two-level evidence once. Input is an immutable pre-merge snapshot."""
from clockwork import *
from common import Scene,base,decode,groupfile,tile_name
from cars import rot,outline
from geo import sample,test_ground
from levels import patch
from forms import ExtendedCatalog,suggestion
from chassis import adjust
from repair_faces import apply
import shapely as sh
import shutil
original=V/'review/roadB'
def strip(q):
    return {k:t for k,t in q.items() if k not in ('v0','nv','f0','nf')}
def forms(s,g,records):
    library=ExtendedCatalog(s);cl=np.load(wk/'cloud.npz')['maxz']
    P=get(V/'area/vehicle_profiles/whole.json')
    assert P['inputs']==sha(original/'vehicles.json') and P['code']==sha(V/'src/profile_clip.py')
    assert set(P['rows'])=={q['id']for q in records}
    changes=[]
    for q in records:
        p=P['rows'][q['id']]
        assert all(t['gi']in q['support_ids'] and str(t['gi']) in cams for t in p['sources'])
        rr,cc=g.rc(q['xy']);n=int(np.ceil(q['size'][0]/g.s))+2
        r,c=np.mgrid[max(0,rr-n):min(g.h,rr+n+1),max(0,cc-n):min(g.w,cc+n+1)]
        uv=((g.xy(r,c)-q['xy'])@rot(np.deg2rad(q['yaw'])).T)/np.array(q['size'][:2])
        use=(abs(uv[...,0])<.45)&(abs(uv[...,1])<.44)
        z=cl[r,c][use]-q['z'];h=q['size'][2]
        rate=np.mean(abs(z-h)<.45) if len(z) else 0.
        new,proxy=suggestion(q,p,rate)
        q.update(shape_review=p.get('best','n/a'),shape_agree=int(p.get('agree',0)),shape_views=len(p['sources']),top_vote=float(rate))
        # A disagreement is not a proof of a class. Keep a visible review flag.
        if not p.get('best') or p['best'] not in ('passenger','van') or q['shape_views']<2:
            q['uncertain']=True
        if new!=q['kind'] or proxy!=q.get('proxy_kind'):
            changes.append(dict(id=q['id'],old=q['kind'],kind=new,proxy=proxy,rate=rate,agree=p['agree'],views=len(p['sources'])))
            q.update(form_prior=q['kind'],kind=new,scale=(np.array(q['size'])/library.choices[new]['dims']).tolist(),uncertain=True,direction_uncertain=True)
            if proxy:q['proxy_kind']=proxy
    # Recheck the actual contact points for every replacement, including tracked bases.
    dump(wk/'vehicles.json',records)
    adjust(s,False);apply(s)
    rows=get(wk/'vehicles.json')
    for q in rows:
        q['adjustment']=q['initial_adjustment']
        if q['touch_uncertain'] or q['time_uncertain']:q['uncertain']=True
    dump(wk/'vehicles.json',rows)
    np.savez(wk/'tracked.npz',**library.models['tracked'])
    old=set(q['id'] for q in get(before/'vehicles.json'));new=set(q['id']for q in rows)
    dump(wk/'vehicle-ids.json',dict(matched=len(old&new),new=len(new-old),retired=sorted(old-new)))
    print('profiles',[(q['id'],q['old'],q['kind'])for q in changes])
    return rows,changes
def layers(s,g,d,rows):
    a=np.load(original/'elevated.npz');h=a['height'];lab=a['id'];r,c=np.nonzero(lab)
    p=np.load(wk/'ground.npz')
    bad=p['domain'][r,c]&(h[r,c]<p['grade'][r,c]+1.45)
    i,j=sh.STRtree([outline(q['xy'],q['yaw'],*q['size'][:2])for q in rows]).query(sh.points(g.xy(r,c)),predicate='intersects')
    lids=lab[r,c]
    ht=np.array([q['z']+q['size'][2] for q in rows])
    bad[i[h[r[i],c[i]]<ht[j]+.35]]=True
    changed=[];objects=[]
    for q in get(original/'levels.json'):
        idx=int(q['id'][1:]);mask=lids==idx
        take=mask&~bad
        if (bad&mask).any():
            if take.sum()*g.s**2<8 and take.sum()<.60*mask.sum():take[:]=False
            changed.append(dict(id=q['id'],conflict=int((bad&mask).sum()),prior=int(mask.sum()),kept=int(take.sum())))
            hit=mask&~take;lab[r[hit],c[hit]]=0;h[r[hit],c[hit]]=np.nan
        if not take.any():continue
        rr,cc=r[take],c[take]
        assert d['valid'][rr,cc].all()
        x=g.xy(rr,cc).mean(0)
        v,f=patch(g,rr,cc,h[rr,cc])
        q.update(area=take.sum()*g.s**2,xy=x,in_core=bool(g.value(d['core'],x,False)),tile=tile_name(x,s.config['tile_m']))
        objects.append((strip(q),v,f,None))
    groupfile(s,'levels',objects)
    assert np.array_equal(lab>0,np.isfinite(h))
    np.savez(wk/'elevated.npz',id=lab,height=h)
    print('upper changes',changed,'m2',int((lab>0).sum())*g.s**2)
    return changed
def roots(s,original=original,save_to=wk):
    source=Scene();source.work=original
    trees=list(decode(source,'trees'));rows=[stem for m,*_ in trees for stem in m['stems']]
    xy=np.array([stem['xy'] for stem in rows]);z=sample(s,xy)
    out=[];j=0;delta=[]
    for m,v,f,p in trees:
        vv=v[p>0].copy().reshape(-1,62,3)
        for stem,u in zip(m['stems'],vv,strict=True):
            assert np.max(abs(u[32]-np.r_[stem['xy'],stem['z']]))<.0001
            good=bool(np.isfinite(z[j]));dz=z[j]-stem['z'] if good else 0.
            j+=1
            if abs(dz)>1e-4:delta.append(dict(id=m['id'],dz=dz))
            u[:16,2]+=dz;u[16:24,2]+=.46*dz;u[32,2]+=dz
            u[34:40,2]+=.43*dz;u[48:54,2]+=.43*dz;u[[46,60],2]+=.43*dz
            assert u[33,2]>u[32,2]+.25
            stem.update(z=stem['z']+dz,on_floor=good,support='projected' if good else 'estimated')
        v[p>0]=vv.reshape(-1,3)
        m['grounded']=sum(t['on_floor']for t in m['stems'])
        if m['grounded']<m['stem_count']:m['uncertain']=True
        out.append((strip(m),v,f,p))
    groupfile(s,'trees',out)
    print('roots',len(z),'revised',len(delta),'unknown',np.isnan(z).sum(),'largest',max([abs(t['dz'])for t in delta],default=0))
    return delta
def run():
    s=Scene();g,d=base(s)
    assert sha(wk/'base.npz')==sha(original/'base.npz')
    for key in ['ground.npz','terrain.npz','terrain.json','car_solutions.json','road-updates.json','buildings.npz','buildings.json','footprints.json']:
        shutil.copyfile(original/key,wk/key)
    test_ground(s)
    rows,changes=forms(s,g,get(original/'vehicles.json'))
    upper=layers(s,g,d,rows)
    td=roots(s)
    dump(wk/'assembly-review.json',dict(vehicles=changes,upper=upper,roots=td))
if __name__=='__main__':run()
