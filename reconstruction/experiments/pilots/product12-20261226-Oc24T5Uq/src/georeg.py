"""Recover each saved modelling chart. Use only the frozen reconstruction roster.
The true physical datum is not inferred by a projection round trip.
"""
from core import *
import math,csv,geo,sys,pyproj
from collections import Counter
def rows(path,key,accepted):
    with path.open(encoding='utf-8-sig',newline='')as wave:
        result={r[key]:r for r in csv.DictReader(wave)if r[key]in accepted}
    req(result.keys()==accepted.keys(),'missing model metadata')
    return result
def inputs(site):
    cfg=sites[site];mode=cfg['adapter'];files={}
    def mark(p):
        files[str(p)]=sha(p)
        return p
    if mode=='area_model':
        c,train=a_frames();mark(ROOT/'coarse/work/A/train.json')
        poses={t['file']:t['C']for t in train.values()};z=None
    else:
        job,fr,_=training(site);mark(PIPE/job['geometry'])
        if mode=='public_project':
            base=PIPE/'outdoor/jobs'/cfg['source']/'first'
            index=load(mark(base/'source.json'))
            source={x['name']:x for x in index['files']if x['role']=='model'}
            poses={t['name']:t['center']for t in fr}
            m=index['origin']
            req(m==load(mark(base/'alignment.json'))['projection'],'wrong projection')
            req(m['alt']=='rel_alt','unrecognized vertical adapter')
            pr=dict(type='linear_degree',latlon_zero_deg=m['latlon'],metres_per_lon_lat_degree=m['xy_per_degree'])
            data=[]
            for k,u in poses.items():
                r=source[k]
                if any(r.get(l)is None for l in ['lat','lon','abs_alt','rel_alt']):continue
                data.append([r['lat'],r['lon'],r['abs_alt'],r['x'],r['y'],r['rel_alt'],*u])
            v=np.asarray(data)
            return pr,'photo_abs_minus_relative',v,files,len(poses),m['source']
        poses={t['key'].replace('__','/'):t['center']for t in fr}
        frz=load(mark(PIPE/'runs'/site/'freeze/freeze_v1.json'))
        hints={t['rel_path']:t for t in frz['photos'] if t['group']=='modeling'}
        req(poses.keys()<=hints.keys(),'non-model record')
        z={n:float(hints[n]['rel_alt'])for n in poses}
    if cfg.get('audit_group'):
        project=Path(os.environ['SFM_GATE1'])
        a=rows(mark(project/cfg['audit_group']/'01_rtk_audit.csv'),'file',poses)
        data=[]
        for n,u in poses.items():
            r=a[n];data.append([*[float(r[l])for l in ('xmp_lat','xmp_lon','xmp_alt_abs','local_x','local_y')],z[n]if z is not None else float(r['local_z']),*u])
        v=np.asarray(data);zone=cfg['utm_zone'];epsg=32600+zone
        grid=pyproj.Transformer.from_crs(4326,epsg,always_xy=True)
        xy=np.column_stack(grid.transform(v[:,1],v[:,0]))
        offset=np.round(np.median(xy-v[:,3:5],axis=0),3)
        req(np.max(abs(xy-v[:,3:5]-offset))<.00051,'grid shift not supported by training controls')
        rev=pyproj.Transformer.from_crs(epsg,4326,always_xy=True)
        pr=dict(type='utm_north',zone=zone,epsg=epsg,grid_zero_m=offset.tolist(),latlon_zero_deg=list(rev.transform(*offset))[::-1])
        return pr,'photo_abs_minus_relative'if z is not None else 'photo_abs_minus_audit_z',v,files,len(poses),'RTK'
    lat,lon=frz['local_origin_latlon']
    a=rows(mark(PIPE/'runs/meta'/(cfg['source']+'_meta.csv')),'rel_path',poses)
    pr=dict(type='linear_degree',latlon_zero_deg=[lat,lon],metres_per_lon_lat_degree=[111320*math.cos(math.radians(lat)),110540.])
    v=np.array([[float(a[k]['lat']),float(a[k]['lon']),float(a[k]['abs_alt']),hints[k]['x'],hints[k]['y'],z[k],*u]for k,u in poses.items()])
    return pr,'photo_abs_minus_relative',v,files,len(poses),'RTK' if all(float(r['rtk_flag'])==50 for r in a.values()) else 'GNSS'
def fit(site):
    pr,zname,v,files,n,quality=inputs(site)
    shift=location(site)
    dz=v[:,2]-v[:,5];offset=float(np.median(dz))
    req(len(v)>0 and np.isfinite(v).all(),'missing control')
    # Flight-level differences remain visible, including ambiguous independent takeoffs.
    stats=dict(n=len(v),min=dz.min(),p05=np.quantile(dz,.05),p50=offset,p95=np.quantile(dz,.95),max=dz.max(),mad=float(np.median(abs(dz-offset))))
    vertical=dict(reference='photo AbsoluteAltitude (m)',photo_absolute_at_metric_zero_m=offset,method='median_'+zname,
      absolute_minus_metric_m=stats,ellipsoidal_verified=False,orthometric_or_normal_verified=False,
      terrain_altitude_instrument_calibrated=False,
      assumption='AbsoluteAltitude is used as an approximate WGS84 ellipsoid height for ENU only. The native geometric Z coordinate is retained. Supply a measured vertical tie before survey use.',
      datum_warning='No verified separation between ellipsoidal and physical heights. Positive height_correction_m adds to the input height. Do not mix without an offset.',
      clusters_over_one_m=bool(np.ptp(np.percentile(dz,[5,95]))>1.))
    g=dict(version=1,site=site,angle_order='latitude longitude',input_horizontal='WGS84 GPS geographic degrees (EPSG:4326), no map obfuscation correction',linear_unit='m',rotation='row-major',axes='projected_east projected_north up',projection=pr,model_shift_m=shift.tolist(),vertical=vertical,geotag_source=quality,
     local_xyz='project(latitude, longitude), absolute_height - vertical.photo_absolute_at_metric_zero_m, then subtract model_shift_m from the 3-vector',
     transform_module='geo.py',enu_note='Tangent frame at local XYZ zero. Retain native projection and shift for exact mapping. Projected XY axes can differ from true east and north.',
     valid_for='this scene only',acceptance_scope='numerical inversion, not absolute geodetic or independent positional accuracy')
    ref=geo.from_local(0.,0.,0.,source=g);a,b=map(math.radians,ref[:2]);s,c=math.sin,math.cos
    R=[[-s(b),c(b),0.],[-s(a)*c(b),-s(a)*s(b),c(a)],[c(a)*c(b),c(a)*s(b),s(a)]]
    g.update(local_zero_lat_lon_h=list(ref),ecef_origin_m=list(geo._ecef(*ref)),ecef_to_enu_rotation=R)
    F=np.asarray([geo.to_local(*v0,source=g)for v0 in v[:,:3]])
    horiz=np.linalg.norm(F[:,:2]+shift[:2]-v[:,3:5],axis=1)
    req(horiz.max()<(.001 if pr['type']=='utm_north'else .0072),'cannot reproduce modelling XY')
    g['training_support']=dict(poses=n,tags=len(v),source_xy_replay_m=total(horiz),
      camera_minus_tag_xy_m=total(np.linalg.norm(F[:,:2]+shift[:2]-v[:,6:8],axis=1)),
      camera_minus_tag_z_abs_m=total(abs(F[:,2]+shift[2]-v[:,8])),
      camera_minus_tag_3d_m=total(np.linalg.norm(F+shift-v[:,6:9],axis=1)))
    J=np.asarray([geo.to_enu(*e,source=g)for e in np.eye(3)]).T
    g['scene_to_enu_derivative_at_zero']=J.tolist()
    fold=P/'inputs'/site
    save(fold/'geo_transform.json',g)
    check=validate(load(fold/'geo_transform.json'),F)
    save(P/'qa/geo'/f'{site}.json',dict(site=site,inputs=files,verification=check,vertical=vertical,support=g['training_support'],geo=sha(fold/'geo_transform.json'),code=sha(P/'src/geo.py')))
    print(site,len(v),'Z zero',round(ref[2],4),'source delta (XY P90 m)',round(g['training_support']['camera_minus_tag_xy_m']['p90'],3),'Z P90',round(g['training_support']['camera_minus_tag_z_abs_m']['p90'],3),'roundtrip max',check['maximum_m'])
def validate(g,F):
    rand=np.random.default_rng(1127);R=np.array(g['ecef_to_enu_rotation'])
    req(abs(np.linalg.det(R)-1)<1e-12 and np.max(abs(R@R.T-np.eye(3)))<1e-12,'invalid ENU rotation')
    pos=np.vstack([F,rand.uniform([-850,-850,-75],[850,850,460],(768,3)),[0,0,0]])
    llh=np.array([geo.from_local(*q,source=g)for q in pos])
    xy=np.array([geo.to_local(*q,source=g)for q in llh])
    enu=np.array([geo.to_enu(*q,source=g)for q in pos])
    from_enu=np.array([geo.enu_to_local(*q,source=g)for q in enu])
    ref=pyproj.Transformer.from_crs(4979,4978,always_xy=True)
    ecef=np.column_stack(ref.transform(llh[:,1],llh[:,0],llh[:,2]))
    reference_enu=(ecef-ecef[-1])@R.T
    gq=g['projection']
    if gq['type']=='utm_north':
        ob=pyproj.Transformer.from_crs(4326,gq['epsg'],always_xy=True)
        native=np.column_stack(ob.transform(llh[:,1],llh[:,0]))-gq['grid_zero_m']
    else:native=(llh[:,[1,0]]-np.asarray(gq['latlon_zero_deg'])[::-1])*gq['metres_per_lon_lat_degree']
    chk=dict(geodetic_roundtrip_m=total(np.linalg.norm(xy-pos,axis=1)),enu_roundtrip_m=total(np.linalg.norm(from_enu-pos,axis=1)),
             ecef_project_m=total(np.linalg.norm(enu-reference_enu,axis=1)),projection_m=total(np.linalg.norm(native-pos[:,:2]-np.array(g['model_shift_m'])[:2],axis=1)))
    top=max(q['max']for q in chk.values())
    req(top<.001,'1 mm closure')
    return dict(**chk,maximum_m=top,gate_pass=True,library_version=pyproj.__version__)
if __name__=='__main__':
    for s in sys.argv[1:]or sites:fit(s)
