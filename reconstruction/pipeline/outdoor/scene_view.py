"""Browser companion for a re-opened Blender mesh. No geometry simplification. Offline only."""
from coreio import *
import html,gzip,base64,io
from PIL import Image
kind={'building':1,'vehicle':2,'tree':3}
def pack_scene(src):
    ui=load(src/'Scene.ui.json');qa=load(src/'qa.json')
    f=src/'render.npz'
    require(sha(src/'Scene.blend')==qa['sha'] and not qa['errors'],'scene changed')
    records={r['id']:r for r in load(src/'inventory.json') if r['status']!='candidate'}
    with np.load(f,allow_pickle=False) as r:
        points=r['xyz'];colors=r['rgb'];layers=r['layer'];index=r['index'];keys=r['id'].tolist()
    N=len(points);q=len(keys)
    require(q==ui['0']['visible'] and len(set(keys))==q and q<65535 and N>0 and N<1<<28,'object count')
    require(index.shape==(N,) and layers.shape==(N,) and points.shape==(N,3,3) and points.dtype==np.float32 and colors.shape==(N,3) and colors.dtype==np.uint8 and np.isfinite(points).all(),'mesh buffers')
    require(index[0]==0 and index[-1]==q-1 and np.all((np.diff(index)==0)|(np.diff(index)==1)),'object order')
    require(set(records)<=set(keys) and layers.max()<10,'incomplete list')
    boundaries=np.r_[0,1+np.where(np.diff(index))[0],N]
    streams=[];ids=[];vcount=0
    pages=[];ends=np.zeros((N,3),'<u4')
    for i,key in enumerate(keys):
        a,b=boundaries[i:i+2]
        lay=int(layers[a]);require((layers[a:b]==lay).all(),'object layers')
        row=records.get(key)
        require((lay in [0,1,2,9])==(row is not None),'record type '+key)
        ty=kind[row['cls']] if row is not None else (4 if lay in [6,8] else 0)
        xyz=points[a:b].reshape(-1,3)
        rows=np.empty((len(xyz),20),np.uint8)
        rows[:,:12]=xyz.astype('<f4',copy=False).view(np.uint8).reshape(-1,12)
        rows[:,12:15]=np.repeat(colors[a:b],3,axis=0)
        rows[:,15]=lay+16*ty
        rows[:,16:20]=np.array([i+1],'<u4').view(np.uint8)
        bits=rows.view('V20').reshape(-1)
        uniq,idx=np.unique(bits,return_inverse=True)
        idx=idx.reshape(-1)
        require(np.array_equal(uniq[idx],bits),'preview geometry mismatch')
        ends[a:b]=idx.reshape(-1,3)+vcount
        vcount+=len(uniq)
        streams.append(uniq.tobytes())
        low=xyz.min(0);high=xyz.max(0)
        pages.append(dict(id=key,kind=ty,layer=lay,faces=int(b-a),c=(high+low)*.5,span=high-low,
            views=len(row['frames']) if row else None,status=row['status'] if row else None))
    require(sum(t['layer'] not in [7,8,9] for t in pages)==ui['1']['visible'],'engineering layers')
    require(ends.max()+1==vcount and sum(t['faces'] for t in pages)==N,'bad preview index')
    raw=b''.join(streams)+ends.tobytes()
    require(len(raw)==20*vcount+12*N,'buffer size')
    packed=gzip.compress(raw,compresslevel=5,mtime=0)
    require(gzip.decompress(packed)==raw,'corrupt preview')
    center=points.reshape(-1,3)
    meta=dict(items=pages,lo=center.min(0),hi=center.max(0),vertices=vcount,faces=N,digest=hashlib.sha256(raw).hexdigest(),scene=qa['sha'],
              full=ui['0']['visible'],engineer=ui['1']['visible'],hidden=ui['2']['visible']-ui['0']['visible'])
    return meta,base64.b64encode(packed).decode('ascii')
def create(src,dest,name,back,credit,selected=None,local=False):
    meta,mesh=pack_scene(src)
    meta['focus']=0
    if selected:
        meta['focus']=next(i+1 for i,t in enumerate(meta['items']) if t['id']==selected and t['kind']==1)
    with Image.open(src/'scene.png') as im:
        im.thumbnail((1050,740))
        img=io.BytesIO();im.convert('RGB').save(img,format='JPEG',quality=91)
        meta['static']='data:image/jpeg;base64,'+base64.b64encode(img.getvalue()).decode('ascii')
    body=(X/'report/scene.template').read_text()
    for k,v in dict(NAME=name,CREDIT=credit,BACK=back,BLEND='assembly/Scene.blend' if local else '场景粗模.blend',BACKLABEL='打开固定图' if local else '对照报告').items():
        body=body.replace('__'+k+'__',html.escape(v))
    meta['actions']=bool(meta['focus'] and not local)
    body=body.replace('__DATA__',json.dumps(meta,default=conv,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    body=body.replace('__LOGIC__',(X/'report/scene.js').read_text())
    body=body.replace('__COMPRESSED__',mesh)
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix('.part');tmp.write_text(body);tmp.replace(dest)
    return dict(bytes=dest.stat().st_size,items=len(meta['items']),faces=meta['faces'],digest=meta['digest'])
if __name__=='__main__':
    name,batch=sys.argv[1:3];root=path_for(name,batch)
    asset=root/'assembly'
    preview=len(sys.argv)>3 and sys.argv[3]=='--test'
    dest=X/'reader_checks'/'scene-example.html' if preview else root/'Browse.html'
    focus=load(root/'agent/decision.json')['id'] if (root/'agent/decision.json').is_file() else None
    print(create(asset,dest,name,'assembly/scene.png','本地照片，仅用于内部核查',selected=focus,local=True))
