"""Restore only independently supported ground and reclassify observed water.
Ground domain is explicit. Water colour never creates geometry."""
from clockwork import *
from common import Grid,Scene,base,groupfile,nearest
from terrain import interior,mesh
from shapely.geometry import shape
from scipy import ndimage as nd
from geo import test_ground
def shores(g,d,f,aux):
    a=dict(np.load(wk/'shore.npz'));r,c=a['rc'].T;rc=(r,c)
    n=a['n'];stats={k:a[k]/np.maximum(1,n) for k in ['d','s','grad','bright','smooth','nd','house','h','r','g','b']}
    pw=stats['d'];ps=stats['s'];flat=stats['smooth'];dark=stats['bright'];absent=stats['nd']
    solid=aux['low'][rc];data=np.load(before/'grade.npz')
    prev=f['cat'][rc];new=prev.copy();water=prev==6
    # Require agreement among multiple photograph directions, semantics and local texture.
    optical=(n>=3)&(flat>.63)&(stats['grad']<6.2)&(stats['house']<.15)&((pw>.08)|(ps>.19))
    texture=(n>=5)&(absent<.55)&(flat<.5)&(solid>=4)&(pw<.10)&(stats['grad']>7.5)
    layer=np.zeros(g.shape,'u1');layer[rc]=1
    report=[];height=f['grade'][rc];old_height=height.copy()
    for id0 in np.unique(a['owner']):
        sel=(a['owner']==id0)&(n>=2);old=sel&water
        if old.sum()<25:continue
        it=dict(seed=int(id0),pixels=int(old.sum()),views=int(np.median(n[old])),dark=float(np.median(dark[old])),solid=float(texture[old].mean()),optical=float(optical[old].mean()),decision='keep')
        report.append(it)
        if it['solid']>.47 and it['optical']<.15 and np.median(solid[old])>=5:
            # Confirmed paved/solid textured patches. Do not call a single photo an observation of water.
            keep_ground=old&(n>=4)&(pw<.20)&(stats['grad']>5.0)
            new[keep_ground]=2
            it.update(decision='solid',removed=int(keep_ground.sum()))
            continue
        src=old&optical&(solid<=3)&(absent>.45)
        if src.sum()<max(20,.40*old.sum()):continue
        med=np.array([np.median(stats[k][src]) for k in ['r','g','b']])
        delta=np.linalg.norm(np.stack([stats[k]for k in ['r','g','b']],axis=-1)-med,axis=1)
        compatible=sel&optical&(delta<=max(19.,.33*np.linalg.norm(med)))&(absent>.49)&(solid<=4)&(abs(height-a['ref'])<1.85)
        candidate=compatible|old
        layer[:]=0;layer[rc]=candidate
        lab,num=nd.label(layer,np.ones((3,3)))
        ids=lab[rc];support=np.bincount(ids[src],minlength=num+1)
        use=compatible&(support[ids]>=5)
        new[use]=6
        # Estimate local level using a robust outer band. Use no extrapolation where there is no ring.
        base=(new==6)&sel
        layer[:]=0;layer[rc]=base
        bank=(nd.maximum_filter(layer,7)>0)&(~layer.astype(bool))&f['domain']&(aux['low']>=4)&(data['n']>=2)
        heights=data['z'][bank]
        heights=heights[np.isfinite(heights)&(abs(heights-np.median(old_height[src]))<=1.25)]
        it.update(decision='continuous',added=int((use&~water).sum()),bank=int(len(heights)))
        if len(heights)>=40 and np.percentile(heights,75)-np.percentile(heights,25)<.9:
            stage=float(np.percentile(heights,20))
            fit=base&(solid<3)&(absent>.55)&(abs(old_height-stage)<1.7)
            height[fit]=stage
            it.update(est_level=stage,level_pixels=fit.sum())
    f['grade'][rc]=height;f['cat'][rc]=new
    changed=prev!=new
    f['estimated_class'][r[changed],c[changed]]=True
    f['observed_class'][r[changed],c[changed]]=False
    out=dict(prior=int(water.sum()),new=int((new==6).sum()),added=int(((new==6)&~water).sum()),removed=int(((new!=6)&water).sum()),z_edits=int((height!=old_height).sum()),by_body=report)
    print('water',[(i['seed'],i.get('added',0),i.get('removed',0),i.get('bank',0),i.get('est_level',None)) for i in report if i['decision']!='keep'])
    return out
def build(s):
    g,d=base(s);fp=get(s.work/'footprints.json');bld=interior(g,[shape(t['poly']) for t in fp])
    f=dict(np.load(before/'ground.npz'));old=f['domain'].copy();oldcat=f['cat'].copy();oldz=f['grade'].copy()
    aux=dict(np.load(wk/'support.npz'));gr=np.load(before/'grade.npz')
    released=f['building']&~bld
    assert not (bld&old).any()
    add=released&d['valid']&d['e']&(aux['low']>=2)&(gr['n']>0)&(abs(gr['z']-d['terrain'])<.65)
    f['building']=bld
    f['domain']|=add;f['low']|=add;f['raw_support']|=add
    near,delta=nearest(oldcat,old&np.isin(oldcat,[2,4,5]))
    col=np.where((delta*g.s<=4.5),near,0)
    f['cat'][add]=col[add]
    f['estimated_class'][add]=(col[add]!=0)
    f['grade'][add]=gr['z'][add]
    checks=shores(g,d,f,aux)
    print('released',released.sum()/4,'added',add.sum()/4,'unfilled',np.sum(released&~add)/4,'outside',np.sum(f['domain']&~d['valid']))
    assert not np.any((f['domain']&~d['valid'])|(~f['domain']&(f['cat']!=255)))
    checks.update(released=released.sum(),floor_recovered=add.sum(),changed=(oldcat!=f['cat']).sum(),water_before=(oldcat==6).sum(),water_after=(f['cat']==6).sum())
    np.savez(s.work/'ground.npz',**f)
    groupfile(s,'terrain',mesh(g,f,s.config['tile_m']))
    test_ground(s)
    dump(s.work/'ground-changes.json',checks)
    return f
if __name__=='__main__':build(Scene())
