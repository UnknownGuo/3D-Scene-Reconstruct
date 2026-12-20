"""Read-only comparison on independent visual sketches and the unchanged support grid."""
from spans import *
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
def envelopes(out,shape):
    a=load(out/'inventory.json');geo=[sh.from_geojson(q['polygon']) for q in a if q['cls']=='building' and q['status']!='candidate']
    u=sh.union_all(geo)
    return cells(u,shape),u,sum(t.area for t in geo)-u.area
def read_sketch(key,shape):
    file=X/'audits'/(key+'.json')
    if not file.exists():return
    d=load(file)
    require(sha(path_for(key,d['ref'])/'diagnostics/color.png') in (X/'audits'/(key+'-reference.sha256')).read_text() and sha(file) in (X/'audits'/(key+'-reference.sha256')).read_text(),'changed reference')
    w,h=d['size'];H,W=shape
    def frompx(name):
        return [cells(sh.Polygon(np.array(v)*[.5*W/w,-.5*H/h]+[0,.5*H]),shape) for v in d[name]]
    pos=frompx('positive');neg=frompx('negative')
    require(not np.any(np.logical_or.reduce(pos)&np.logical_or.reduce(neg)),'sketch overlap')
    return pos,neg
def overview(image,foot,marks=None):
    a=Image.fromarray(np.ascontiguousarray(image[::-1])).convert('RGB')
    w,h=a.size;scale=max(.5,min(2.5,1280/max(w,h)))
    a=a.resize((round(w*scale),round(h*scale)))
    sx=a.width/w;sy=a.height/h
    draw=ImageDraw.Draw(a,'RGBA')
    if marks:
        for masks,col in zip(marks,[(45,233,190,65),(45,112,247,66)]):
            for mask in masks:
                parts,_=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                for p in parts:
                    if len(p)<3:continue
                    draw.polygon([((x+.5)*sx,(h-y-.5)*sy) for x,y in p.reshape(-1,2)],fill=col,outline=col[:3]+(255,),width=2)
    for v in objects.multis(foot):
        for ring in [v.exterior,*v.interiors]:
            pts=[(x*sx*2,(h-2*y)*sy)for x,y in ring.coords]
            draw.line(pts,fill=(81,36,24,230),width=5,joint='curve')
            draw.line(pts,fill=(255,202,66,255),width=3,joint='curve')
    return a
def evaluate(root):
    proof=load(root/'structure.json')
    if not proof['applied']:log('no change');return
    prior=path_for(root.parent.name,proof['parent']);out=root/'assembly'
    require(sha(prior/'assembly/Scene.blend')==proof['old_scene'] and sha(out/'land.npz')==proof['ground'] and sha(out/'section_evidence.npz')==proof['demotion_map'],'scene binding')
    result={}
    folder=root/'diagnostics';folder.mkdir(exist_ok=True)
    old=arrays(prior/'assembly/land.npz');data=arrays(out/'section_evidence.npz')
    z=old['z']
    sketches=read_sketch(root.parent.name,z.shape)
    orig=np.load(out/'grid.npz')['rgb']
    for k,target in [('before',prior),('after',root)]:
        t=target/'assembly';h=arrays(t/'land.npz')
        footprint,g,overlap=envelopes(t,z.shape)
        valid=measured_floor(h)
        black=(h['cls']==0)&(h['src']>0)
        high=data['demoted']
        cover=(footprint&high)
        stats0=dict(footprint=int(footprint.sum()),area=g.area,overlap=overlap,ground=int(valid.sum()),roof_as_ground=int((valid&high).sum()),withdrawn_under_footprint=int(cover.sum()),black=int(black.sum()),
            under=int((black&footprint).sum()),outside=int((black&~footprint).sum()),water_overlap=int(((h['w']>0)&footprint).sum()),bounds=[int(v)for v in z.shape])
        if sketches:
            for which,marks in zip(['positive','negative'],sketches):
                v=np.logical_or.reduce(marks)
                stats0[which]=dict(places=len(marks),size=int(v.sum()),covered=int((footprint&v).sum()),ground=int((valid&v).sum()),by_area=[np.mean(footprint[a]) for a in marks])
        result[k]=stats0
        overview(orig,g,sketches).save(folder/('footprint-'+k+'.jpg'),quality=94)
        stats0['separation_pass']=bool(overlap<1.e-4 and not stats0['water_overlap'])
    check=measured_floor(old)&~data['demoted']
    require(np.array_equal(old['h'][check],h['h'][check]) and np.array_equal(old['src'][check],h['src'][check]),'changed lower surface')
    require(np.array_equal(h['w'],old['w']) and np.array_equal(old['level'],h['level'],equal_nan=True),'changed water')
    if sketches:require(result['after']['negative']['covered']<=result['before']['negative']['covered'],'control intrusion')
    result.update(scene=sha(out/'Scene.blend'),case=sha(root/'structure.json'))
    save(folder/'footprints.json',result)
    for k in ['before','after']:
        rec=result[k]
        log(k,'physically disjoint',rec['separation_pass'],'overlap',rec['overlap'],'interior',rec.get('positive',{}).get('covered'),'low',rec.get('negative',{}).get('covered'),'black under building',rec['under'],'black elsewhere',rec['outside'])
    for k in ['after','before']:
        stats0=result[k];overlap=stats0['overlap']
        assert overlap<1.e-4 and not stats0['water_overlap'],(k,stats0['overlap'],stats0['water_overlap'])
if __name__=='__main__':evaluate(path_for(*sys.argv[1:3]))
