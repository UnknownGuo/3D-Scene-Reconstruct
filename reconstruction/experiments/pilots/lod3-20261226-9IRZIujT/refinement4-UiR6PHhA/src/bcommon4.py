"""Blender IO only. The script can never save into the source directories."""
from pathlib import Path
import hashlib,json,os,sys,bpy,math,re
import numpy as np
from mathutils import Vector,Matrix
B=bpy.data;C=bpy.context
root=Path(os.environ.get('V4_WORK',os.environ['V4'])).resolve()
parse=lambda p:json.loads(p.read_text())
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(v,err):
    if not v:raise ValueError(str(err))
def input_file(site):return Path(os.environ['L'])/'batch'/site/'model.blend'
cohort=parse(root/'inventory'/'cohort.json')
NEW='01 · LoD3 构件候选'
OLD='02 · LoD2.2 原始基线'
def open_blend(path,ui=False):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=ui,use_scripts=False)
    C.window.view_layer=C.scene.view_layers[0];C.view_layer.update()
def supplied(label,pilot=False):
    need(re.fullmatch('[A-Za-z0-9_-]+',label),'run label')
    loc=root/('runs'if pilot else'delivery')/label
    if pilot:return loc,None
    seal=parse(loc/'locked.json')
    need(seal['cohort']==digest(root/'inventory'/'cohort.json')and set(seal['keys'])==set(cohort['rows']),'invalid lock')
    return loc,seal
def base(k):
    with np.load(root/'cases'/k/'base.npz')as f:return dict(f)
def spec(loc,seal,k):
    need(k in cohort['rows'],'unlisted key')
    q=loc/k
    if seal:
        need(seal['keys'][k]['assembly']==digest(q/'assembly.json')and seal['keys'][k]['geometry']==digest(q/'geometry.npz'),'release geometry')
        m=parse(q/'assembly.json')
        fp=q/'geometry.npz'
    else:
        m=parse(q/'plan.json');fp=q/'visible_host.npz'
    need(m['key']==k and not m['formal']and m['modeling_only'],'case binding')
    if not fp.exists():
        need(not m['cuts'] and not m['deck'],'absent altered host')
        return m,base(k)
    with np.load(fp) as f:return m,dict(f)
def views(sc):return {o.name for o in sc.objects if o.type=='MESH'and o.visible_get(view_layer=sc.view_layers[0])}
def worldverts(o):
    v=np.empty(len(o.data.vertices)*3,'f')
    o.data.vertices.foreach_get('co',v)
    m=np.array(o.matrix_world)
    return v.reshape(-1,3)@m[:3,:3].T+m[:3,3]
def signature(o):
    h=hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').round(5).tobytes())
    if o.type=='MESH':
        for col,field,dt,n in ((o.data.vertices,'co','f',3),(o.data.loops,'vertex_index','i',1),(o.data.polygons,'material_index','i',1)):
            buf=np.empty(len(col)*n,dt);col.foreach_get(field,buf);h.update(buf.tobytes())
    return h.hexdigest()
def exact(p):
    if p['shape']=='mesh':return np.array(p['vertices']),p['triangles']
    if p['shape']=='box':xy=[(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    else:
        need(p['shape']=='cylinder',p['shape'])
        xy=[(.5*math.cos(i*math.pi/12),.5*math.sin(i*math.pi/12)) for i in range(24)]
    a,b,c=p['size'];v=[(x*a,y*b,z*c)for z in [-.5,.5]for x,y in xy];n=len(xy)
    f=[tuple(reversed(range(n))),tuple(range(n,n*2))]+[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]
    return np.array(v),f
def serialized(k,o):
    return {a:b for a,b in o.items()if a!='parts'}
def target_keys(loc,seal,selection):
    listed=seal['keys']if seal else cohort['rows']
    if not selection:
        need(seal,'missing test cases');return list(listed)
    keys=[k for k in listed if k in selection or k.split('/')[0] in selection]
    need(keys and all(any(k==x or k.split('/')[0]==x for k in keys)for x in selection),'key not registered')
    return keys
def archive(path,data):
    p=path.with_suffix('.partial')
    p.write_text(json.dumps(data,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False))
    p.replace(path)
def rootargs():
    args=sys.argv[sys.argv.index('--')+1:]
    mode,label=args[:2];pilot='sample' in mode
    loc,seal=supplied(label,pilot)
    return mode,loc,seal,target_keys(loc,seal,args[2:])
