"""Turn frozen diagnostics into a private offline visual index. Only HTML and display images leave Linux."""
from aggregate4 import *
from functools import lru_cache
from coverage4 import status as exposure
import json,re
cv2.setNumThreads(1)
REPORT=D/'report'
def number(v,n=3):return round(float(v),n)
def norm(v):
    if isinstance(v,dict):return {k:norm(x)for k,x in v.items()}
    if isinstance(v,(list,tuple)):return list(map(norm,v))
    if isinstance(v,np.ndarray):return norm(v.tolist())
    if isinstance(v,np.generic):return norm(v.item())
    if isinstance(v,float):return round(v,7)
    return v
def unit_info(o,m,images):
    need(o['id']==m['id']==images['id']and o['kind']==m['kind'],'wrong object')
    parts=o['parts'];e=o['evidence'];v=m['measure']
    item=dict(id=o['id'],kind=o['kind'],quality=e.get('quality','prior_aperture'),choice=o['choice']['selected'],
        state=o['state'],frames=e['frame_ids'],parts=len(parts),fit=sum(p['basis']=='image_fit'for p in parts),contact=len(o.get('contacts',[])),
        pixels=v['pixels'],views=v['views'],seen=o['primary']['views'],shots=images['photos'])
    if v['pixels']:item.update(mae=[v['mae2'][j]for j in [0,1,3]],near=[v['within30'][j]for j in [0,1,3]])
    tags=[]
    if o['kind']=='solar_thermal':
        tags.extend(['横桶宽 %.2f m'%e['width'],'估计管排倾角 %.0f°'%e['pitch_deg'],'推断 %d 支集热管'%sum(p['name']=='tube'for p in parts)])
        if e.get('appealed'):tags.append('扩大取景后恢复')
        if e.get('collector_inferred'):tags.append('管排含补全')
    if o['kind']=='pv_array':
        tags.extend(['%d 行 × %d 列'%(e['rows'],e['cols']),'保留 %d 块'%e['modules'],'格距 %.2f × %.2f m'%(e['dx'],e['dy'])])
        item['grid']=[''.join('1'if x else'0'for x in row)for row in e['occupied']]
    if o['kind']in WALL and 'width'in e:
        tags.append('宽 %.2f × 高 %.2f m'%(e['width'],e['height']))
        if 'side'in e:item['side']=e['side']
        if o['choice']['selected']=='trimmed_wall':tags.append('窗门框向内调整 8.1 cm')
        elif o['kind']!='clerestory':tags.append('外置，未切墙')
        if e.get('aperture',{}).get('geometry_retry'):tags.append('在同一墙面重新找边')
    if o['kind']=='guarded_bay':tags.append('推断外护栏')
    if o['kind']=='hvac':
        rings=sum(p['name']=='fan_ring'for p in parts)
        if rings:tags.append('模型含 %d 个风扇口'%rings)
        if e.get('rotor_fit',{}).get('adopt'):tags.append('按风扇中心定位')
    if o['kind']=='roof_beam':tags.extend(['两端搭接','梁高按先验'])
    if o['kind']=='glazed_roof':tags.extend(['分格采光顶','材质与功能待确认'])
    if o['kind']in ('chimney','vent','hvac','duct','tank') and 'height'in e:tags.append('局部高差 %.2f m'%e['height'])
    if not tags:tags.append('形状与用途待现场核对')
    item['tags']=tags
    return item
def classify_rejections(a):
    def reason(value):
        for match,txt in [('multiple wall|off host|wall discontinuity|second frame|wall depth','墙面不连续或跨越不同平面'),('non aperture|trustworthy frame|occluded wall|weak gate|contrast|bad group','门窗外观或可见范围不足'),
            ('dimensions|aspect|disproportionate|size|shape|scale|tiny|excessive','尺度或比例不合理'),('own|same |duplicate|overlap|conflict','重复候选或空间冲突'),
            ('classification|class|rival|type|unresolved|interpretations|uncertain|feature|evidence|identification|nonuniform','设备类型或几何证据不足'),
            ('contact|clearance|support|placement|overhang|mount|intersect|foot|height|slope|pedestal|steep','无法稳定支承或与主体相交'),
            ('depth|regression|loss|worse','拟合深度不支持')]:
            if re.search(match,value.lower()):return txt
        return '其他候选约束未满足'
    reasons=Counter(reason(str(o.get('reason','')))for o in a['rejected'])
    reasons.update('主视角拟合或归属检查后关闭'for o in a['objects']if not o['active'])
    return reasons
def chart(site,keys):
    src=load(R/(site+'_hosts.json'));shapes=[sh.from_geojson(src[k]['roof']) for k in keys]
    a,b,c,d=sh.total_bounds(shapes);scale=min(935/max(.01,c-a),396/max(.01,d-b))
    def rings(poly):
        def point(x,y):return '%.1f,%.1f'%(500+(x-(a+c)*.5)*scale,220-(y-(b+d)*.5)*scale)
        s=[]
        for pg in sh.get_parts(poly.simplify(.6/scale,preserve_topology=True)):
            for rx in ([pg.exterior]+list(pg.interiors)):
                pts=list(rx.coords)
                s.append('M'+'L'.join(point(x,y)for x,y in pts[:-1])+'Z')
        return ''.join(s)
    return dict(paths={k:rings(p) for k,p in zip(keys,shapes)})
def proof_images():
    sources=dict(reconsider='reconsider/village_farm/B076/ray0.png',lack='reconsider/village_farm/B081/ray0.png',
        pv='cases/village_farm/B061/array0_accepted.png',rotors='docs/plymouth_B013_centers.jpg',vent='round/plymouth/B147/upright00.png',
        proposal='roofstudy/b_block/B004/visible.jpg',terrace='roofstudy/b_block/B004/oblique.jpg',
        cold='work/fresh82/reconsider/village_farm/B082/ray1.png',shutter='docs/plymouth_B114gate_face1_1_0.jpg',shutter_angles='docs/gate_photo.jpg')
    proofs={}
    for key,file in sources.items():
        origin=D/file;img=cv2.imread(str(origin));need(img is not None,'proof photo')
        path=REPORT/'proofs'/(key+'.webp');webp(path,img,1670)
        proofs[key]=dict(origin=file,sha=digest(origin),display=digest(path))
    write(D/'docs/proof_links.json',proofs)
def rowdata(out,seal,label,r):
    k=r['key'];a,_,obs=read_assembly(out,seal,k);dst=asset(k)
    review=load(locations(label,k)/'assessment.json');view=load(dst/'views.json');turn=load(dst/'orbit.json');unit=load(dst/'units'/'units.json')
    need(view['decision']==turn['sha']==unit['assembly']==seal['keys'][k]['assembly'],'unmatched assembly layers')
    need(len(obs)==len(review['per_object'])==len(unit['rows']),'evidence panel count')
    item={key:r[key]for key in ('key','site','bid','area','clipped','category','old','groups','parts','review','primary','objects','old_objects','modules','lowered','holes','limited','effect','inactive','observability','contacts','fans','alternatives')}
    item['early']=r['tag']=='v3'
    value=r['measured']['union'];item['measure']={k:value[k]for k in ('pixels','views','mae2','within30')if k in value}
    attr=load(locations(label,k)/'attribution.json')
    if attr['pixels']:
        item['residual']=dict(frame=attr['frame'],foreground=attr['foreground']['pixels'],closer=attr['closer'],further=attr['further'],change=attr['change'],
           changes=[[name,j['pixels'],j['mae2'][1],j['mae2'][3],j['sum_abs2'][3]-j['sum_abs2'][1]]for name,j in sorted(attr['by_kind'].items(),key=lambda t:-abs(t[1]['sum_abs2'][3]-t[1]['sum_abs2'][1]))])
    item['pick']={n:r['observation'][n]for n in ('role','i','visible','pixels')}
    item['sides']=view['sides'];item['focus']=view['focus']or[]
    item['points']={v:w['tips']for v,w in view['metrics'].items()if v in ['v4','opposite','detail','top']}
    item['details']=[unit_info(o,m,u)for o,m,u in zip(obs,review['per_object'],unit['rows'])]
    addon=load(dst/'units'/'additional.json')
    need(addon['initial']==digest(dst/'units'/'units.json'),'facade batch')
    for obj in item['details']:
        addition=addon['extras'].get(obj['id'],[])
        if addition:obj['shots']+=addition;obj['more']=True
    item['reasons']=classify_rejections(a);item['available']=exposure(k)
    if a.get('court'):
        info=a['court']
        item['court']=[info['previous']['mid'],info['assembled']['mid'],info['overhead_members']]
    return item
def verification(label,keys):
    p=D/'delivery'/label;layers=[];sites=sorted({k.split('/')[0]for k in keys})
    for k in list(keys)+sites:
        suffix='Building' if '/'in k else 'Scene'
        t=load(p/k/(suffix+'.verified.json'))
        need(not t['formal'] and t['registered']and t['independent_meshes'],'bad blender manifest')
        layers.append(t)
    return dict(count=len(layers),part_mm=max(t['max_part_io_m']for t in layers)*1000,host_mm=max(t['max_host_io_m']for t in layers)*1000,version=layers[0]['blender'])
def render_report(label):
    out,seal=read_release(label)
    data=load(D/'review'/label/'summary.json');need(data['release']==digest(out/'locked.json'),'wrong evaluation')
    keys=list(seal['keys'])
    data['context']=load(D/'review'/label/'attribution.json')
    data['requests']=load(D/'docs/visual_cache.json')['checked']
    data['rows']=[rowdata(out,seal,label,r)for r in data['rows']]
    data['maps']={s:chart(s,[k for k in keys if k.startswith(s+'/')])for s in data['sites']}
    data['verify']=verification(label,keys)
    data['heaters']=dict(old=sum(bool(t['old_objects'].get('solar_thermal'))for t in data['rows']),new=sum(bool(t['objects'].get('solar_thermal'))for t in data['rows']))
    data['unitshots']=sum(len(o['shots'])for t in data['rows']for o in t['details'])
    data['blank']=sum(not o['shots']for t in data['rows']for o in t['details'])
    data['extension']=load(D/'docs/extra_photos.json')
    data['plate']=sum(o['fit']for t in data['rows']for o in t['details'])
    data['turns']=sum(16*(1+bool(t['groups']))for t in data['rows'])
    data['tank']={n:load(R/'tanks.json')[n]for n in ('proposals','total','buildings','missing')}
    data['v4']=str(SOURCE).replace(str(Path.home()),'~');data['label']=label
    data['cache']=load(D/'work/photorefit/source_check.json')
    if (D/'work/regenerated/source_check.json').is_file():
        allrun=load(D/'work/regenerated/source_check.json')
        data['allrun']={n:v for n,v in allrun.items() if n not in ('rows','trial','release')}
        data['allrun']['changed_evidence']=sum(t['primary_metadata_changed'] for t in allrun['rows'])
    data['shallow']={s:sum(g['choice']==s for t in data['rows']for g in t['details'])for s in ['shallow_frame','lower_racking','trimmed_wall','original']}
    data['hostonly']=dict(walls=sum(bool(t['available']['walls'])for t in data['rows']if not t['groups']),peaks=sum(bool(t['available']['volumes'])for t in data['rows']if not t['groups']))
    data['replay']=load(D/'docs/numeric_replay.json') if (D/'docs/numeric_replay.json').exists()else None
    proof_images()
    from enrich4 import supplement
    supplement(data)
    packed=json.dumps(norm(data),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    tpl=(SOURCE/'src/report.html').read_text();need(tpl.count('##DATA##')==1,'missing data slot')
    temp=REPORT/'index.tmp';temp.write_text(tpl.replace('##DATA##',packed));temp.replace(REPORT/'index.html')
    print('REPORT',len(keys),len(packed),'photos',data['unitshots'],'blank',data['blank'],'turns',data['turns'],'blender',data['verify'])
if __name__=='__main__':render_report(sys.argv[1])
