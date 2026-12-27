"""Welded bank geometry, inherited dam stations, and depth/shore contrast from all training rays."""
from sources import *
from sampler import Terrain
from scipy import ndimage as nd
import csv,sys
folder=QA/'cross'
def quant(x):
    y=np.asarray(x);y=y[np.isfinite(y)]
    if not len(y):return dict(n=0)
    keys=['min','p05','p10','p25','p50','p75','p90','p95','max']
    return dict(n=int(len(y)),**dict(zip(keys,np.percentile(y,[0,5,10,25,50,75,90,95,100]))))
def waterwide(site):
    t=Terrain(site);m=load(QA/(site+'.json'));a=scene(site)
    w=t.mat==MAT.index('water');z=t.z;grp=t.group;connected,n=nd.label(w)
    assert np.array_equal(w,grp>=100)
    assert np.all(np.ptp(z[w],axis=1)==0)
    rows=[]
    for i,sl in enumerate(nd.find_objects(connected),1):
        b=connected[sl]==i
        levels=np.unique(z[sl][b]);labels=np.unique(grp[sl][b])
        assert len(levels)==len(labels)==1
        original=a.level[sl][b];original=original[np.isfinite(original)]
        h=float(levels[0]);q=original-h
        rows.append(dict(id=i,group=int(labels[0]),cells=int(b.sum()),z_m=h,source_spread_m=quant(q),
                         same_prior=bool(len(original) and np.max(abs(q))<.0001)))
    # All XY-neighbour pairs sharing even a single diagonal corner must have the same physical water elevation.
    for u,v in [(np.s_[:-1,1:],np.s_[1:,:-1]),(np.s_[1:,1:],np.s_[:-1,:-1])]:
        sel=w[u]&w[v];assert np.all(z[u][sel,0]==z[v][sel,0])
    details=dict(terrain=t.version,water_cells=int(w.sum()),components=n,levels=len(np.unique(z[w])),mixed_input=int(sum(np.ptp(q['prior_p10_p90'])>.1 for q in m['basins'])),output_ptp_per_body_m=0.,water_risers=m['checks']['riser_bank'],independent_level=False,basins=rows,classifier=m['artificial_paving'])
    if 'bridge'in m:
        q=m['bridge'];u=np.asarray(q['axis']);n=np.array([-u[1],u[0]])
        start,stop=q['span'];d=np.arange(start+.05,stop,.10)
        c=np.asarray(q['origin'])
        xy=c+d[:,None]*u
        offset=np.array([-.75,-.35,0,.35,.75]);grid=xy[:,None,:]+offset[:,None]*n
        base=t.query(grid);qz=(grid-c)@np.asarray(q['plane'][:2])+q['plane'][2]-q['assumed_thickness']
        inner=(d>=start+2.)&(d<=stop-2.)
        gap=qz-base['z']
        est=base['mat']=='water'
        one=np.unique(connected[np.floor((grid[inner,:,1]-t.origin[1])/.5).astype(int),np.floor((grid[inner,:,0]-t.origin[0])/.5).astype(int)])
        allm=grp[w];wc=int(((grp==q['chosen']+100)&w).sum());prior=int(np.sum((grp==q['chosen']+100)&np.isfinite(a.level)))
        bridge=dict(span=float(stop-start),interior_samples=int(est[inner].size),interior_water=int(est[inner].sum()),interior_dry=int((~est[inner]).sum()),interior_gap_m=quant(gap[inner]),interior_component_ids=one,near_single_body=bool((len(one)==1)and(one[0]!=0)),connected_prior_water_cells=prior,inferred_water_cells=wc-prior,end_gaps_m=gap[[0,-1]],water_levels=[j['level']for j in q['bank_options']],origin=c,axis=u,estimate='deck-plane minus assumed thickness. Does not check piers, actual rendered deck or abutment solids')
        details['bridge']=bridge
        np.savez_compressed(folder/'bridge.npz',xy=grid,z=base['z'],water=est,distance=d-start,under=qz,inner=inner,offset=offset)
        print('bridge',bridge)
    dump(folder/(site+'.json'),details)
    print(site,details['components'],details['levels'],details['water_cells'],details['mixed_input'])
def dam(site):
    source=M/'logs/dam42.json';old=load(source);t=Terrain(site);w=t.mat==MAT.index('water');z=t.z
    xy=np.asarray([q['station']for q in old['rows']]);assert len(xy)==300
    h=t(xy,'low');meta=t.query(xy,'low')
    assert np.ptp(z[w])==0 and np.isclose(z[w][0,0],old['level'])
    assert np.allclose(xy[:,0],np.arange(t.shape[1])*.5+t.origin[0]+.25)
    j=np.floor((xy[:,1]-t.origin[1])/.5).astype(int)
    i=np.arange(len(j));rowid=np.arange(t.shape[0])[:,None]
    lake=w&(rowid>=j)
    start=np.where(lake.any(0),lake.argmax(axis=0),t.shape[0])
    band=(rowid>=j)&(rowid<start)
    placeholder=band&(t.ev==2)
    level=float(old['level']);delta=h-level
    rows=[]
    for k in range(30):
        ids=np.arange(10*k,10*(k+1))
        rows.append(dict(group=k+1,n=10,direct=int((meta['evidence'][ids]=='observed').sum()),min_freeboard_m=float(delta[ids].min()),
                         overtopped=int((delta[ids]<=0).sum()),water_at_crest=int((meta['mat'][ids]=='water').sum()),
                         first_water=int(lake[:,ids].any(0).sum()),any_placeholder_slopes=int(placeholder[:,ids].any(0).sum()),low_30cm=int((delta[ids]<.30).sum())))
    report=dict(site=site,terrain=t.version,source=str(source),source_sha=sha(source),n=len(xy),groups=30,water_level_m=level,continuous_crest=True,
        projected_length_m=150.,arc_length_m=old['summary']['nearby_arc_m'],freeboard_m=quant(delta),direct=int((meta['evidence']=='observed').sum()),
        previous_direct=int(sum(x['direct'] for x in old['rows'])),first_water_columns=int(lake.any(0).sum()),columns_with_placeholder_bank=int(placeholder.any(0).sum()),
        minimum_vs_old_m=float(delta.min()-old['summary']['min_dz']),inundation_groups=sum(x['overtopped']>0 or x['water_at_crest']>0 for x in rows),
        freeboard_under_30cm_groups=sum(x['low_30cm']>0 for x in rows),same_development_crest=True,rows=rows)
    # The sampled station criterion is reported separately from the continuous reconstructed crest.
    a,b=old['coef'];knots=[np.arange(t.shape[1]+1)*.5+t.origin[0]]
    for slope,intercept in [(a,b),(a-1,b)]:
        lo,hi=sorted([slope*0+intercept,slope*150+intercept])
        idx=np.arange(np.ceil(lo*2),np.floor(hi*2)+1)
        knots.append((idx*.5-intercept)/slope)
    x=np.unique(np.concatenate(knots));y=a*x+b;continuous=t(np.c_[x,y],side='low')
    report['exact_segment_min_m']=float(continuous.min()-level)
    report['exact_intersection_knots']=len(x)
    assert np.isfinite(continuous).all()
    dump(folder/'dam.json',report)
    np.savez_compressed(folder/'dam.npz',station=xy,height=h,previous=np.array([x['z']for x in old['rows']]),delta=delta,observed=meta['evidence']=='observed',water_y=start*.5+t.origin[1],placeholder_m=placeholder.sum(0)*.5,knots_x=x,knots_y=y,knots_delta=continuous-level)
    print('dam',{k:j for k,j in report.items()if k not in ['source','source_sha','terrain','rows']})
def hydro(site):
    t=Terrain(site);w=t.mat==MAT.index('water');z=t.z;assert np.ptp(z[w])==0;level=float(z[w][0,0])
    job=load(S/site/'job.json');deps={}
    base=lambda k:bind(deps,R/job['base'][k],job['files'][job['base'][k]])
    raw=np.load(base('water.npz'));plane=np.load(base('plane.npz'))
    priors=load(bind(deps,base('water.npz').with_suffix('.json')))['bodies']
    assert len(priors)==1 and not priors[0]['independent_height']
    metadata=priors[0];edges=np.array(metadata['edges']);assert np.array_equal(w,raw['w']>0)
    ref=P/'work/lines'/site
    report=load(bind(deps,ref/'rays.json'))
    a=np.memmap(bind(deps,ref/'rays.bin',report['rays_sha']),mode='r',dtype=np.dtype([tuple(x[:2])+((x[2],)if len(x)>2 else ())for x in report['dtype']]))
    c=np.load(bind(deps,ref/'support.npz',report['support']))['camera']
    assert (a['kind']==0).all()
    p=P/'qa/clear1'/site;pre=load(bind(deps,p/'results.json'));assert pre['mesh']==t.version and pre['observations']==sha(ref/'rays.json')
    h=np.load(bind(deps,p/'hits.npz'));ids=h['index'][h['confirmed']&(h['material']==MAT.index('water'))]
    selected=np.zeros(len(a),bool);selected[ids]=True
    pts=a['pos'].astype(float);C=c[a['camera']]
    ratio=(level-C[:,2])/(pts[:,2]-C[:,2])
    xy=C[:,:2]+(pts[:,:2]-C[:,:2])*ratio[:,None]
    col,row=np.floor((xy-t.origin)*2).astype(int).T
    eligible=(row>=0)&(col>=0)&(col<w.shape[1])&(row<w.shape[0])&(ratio>0)
    distance=nd.distance_transform_edt(w)*.5;outside=nd.distance_transform_edt(~w)*.5
    shore=np.zeros(len(row));shore[eligible]=distance[row[eligible],col[eligible]]
    inside=shore>0
    delta=pts[:,2]-level
    def summarize(mask):
        cams=a['camera'][mask];dz=delta[mask]
        per=[np.median(dz[cams==i])for i in np.unique(cams) if np.count_nonzero(cams==i)>=20]
        return dict(all=quant(dz),camera_medians_n20=quant(per),cameras=int(len(np.unique(cams))),below30cm=int((dz<-.3).sum()),above30cm=int((dz>.3).sum()),early_dual=int((selected&mask).sum()))
    cuts={'all':inside,'near1m':inside&(shore<=1),'one_to_five':(shore>1)&(shore<=5),'five_to_fifteen':(shore>5)&(shore<=15),'further':shore>15,'early_dual':selected}
    notes={k:summarize(m)for k,m in cuts.items()}
    D=plane['z']-level;valid=plane['good']&np.isfinite(D)
    lanes={}
    for lo,hi in ((0,.5),(.5,1.5),(1.5,3.)):
        q=(outside>lo)&(outside<=hi)&valid
        lanes[str(lo)+'_'+str(hi)]=quant(D[q])
    # Extrapolation through the dry-bank cross-sections is only a local ruler, not an independent water gauge.
    slopes=[];profile=[]
    for j in range(w.shape[1]):
        ys=np.flatnonzero(w[:,j])
        if not len(ys):continue
        row0=ys[0];ids0=np.arange(max(0,row0-6),row0)
        ok=valid[ids0,j];idx=ids0[ok]
        if len(idx)<4:continue
        pos=(row0-idx)*.5-.25;v=D[idx,j]
        p=np.polyfit(pos,v,1);err=abs(np.polyval(p,pos)-v)
        slopes.append((j,row0,p[0],p[1],np.max(err),len(idx)))
        if np.max(err)<=.15 and p[0]>=0:profile.append(p[1])
    res=dict(site=site,terrain=t.version,source=deps,n_depth=len(a),n_frames=len(c),level_m=level,independent_level=False,edge_medians_minus_prior_m=edges-level,
             wet_cells=int(w.sum()),primary_mask=int(metadata['multi']),secondary_only=int(metadata['secondary_only']),by_ray=notes,valid_outer_bank_z=lanes,
             fit_to_boundary=dict(profiles=len(slopes),eligible=quant(profile),selection='4+ supported dry cells in the 3 m approach, monotone shore, max line residual 0.15 m'),
             interpretation='A horizontal prior. Water depth returns, edge reflectance and vertical bank uncertainty do not establish an absolute level. The one-sided early subset cannot estimate level bias.')
    dump(folder/'hydro.json',res)
    np.savez_compressed(folder/'hydro.npz',approach=np.asarray(slopes),xy_level=xy,endpoint=pts,delta=delta,shore=shore,early=selected,camera=a['camera'],outer=outside,ground_delta=D,good=valid)
    print('hydro',len(ids),inside.sum(),res['fit_to_boundary'])
if __name__=='__main__':
    for s in os.environ['SITES'].split():waterwide(s)
    dam('reservoir');hydro('reservoir')
