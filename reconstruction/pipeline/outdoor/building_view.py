"""Generate a self-contained viewer for the exact checked single-building mesh. No network or executable asset code."""
from coreio import *
import base64,html,io
from PIL import Image
def uri(p):
    require(p.is_file() and p.suffix=='.png','viewer expected PNG')
    return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
def make_view(src,dest,name,back,credit,local=False):
    plan=load(src/'decision.json');record=load(src/'asset-check.json')
    require(sha(src/'Building.blend')==record['sha256'],'detail asset drift')
    def obj(k):
        d=src/k;meta=load(d/'body.json')
        require(sha(d/'mesh.npz')==meta['mesh'],'mesh drift')
        data=np.load(d/'mesh.npz');v,f=data['v'],data['f']
        require(f.ndim==2 and f.shape[1]==3 and np.isfinite(v).all() and f.max()<len(v) and f.min()>=0,'bad mesh')
        coords=dict(v=v,f=f,panels=meta['details'].get('panel_xyz',[]))
        if meta['texture']:
            require(meta['texture']==sha(d/'atlas.png'),'texture drift')
            uv=data['uv'].copy()
            with Image.open(d/'atlas.png') as im:size=im.size
            tex=src/'baking'
            method=np.load(tex/'atlas_source.npz')['method']
            require(method.shape==size[::-1] and method.min()>=0 and method.max()<=2,'unexpected coverage')
            colors=np.array([[226,224,216],[28,141,143],[233,174,79]],dtype='u1')
            mask=io.BytesIO();Image.fromarray(colors[method]).save(mask,format='PNG')
            mask_uri='data:image/png;base64,'+base64.b64encode(mask.getvalue()).decode('ascii')
            ok=np.isfinite(uv).all((1,2))
            uv=uv/np.asarray(size);uv[~ok]=-1
            require(uv[ok].min()>=-.001 and uv[ok].max()<=1.001,'invalid mapping')
            coords.update(uv=uv,rgb=uri(d/'atlas.png'),proof=mask_uri)
        return coords
    after=obj('final');before=obj('initial')
    require(len(after['f'])==record['faces'] and len(after['v'])==record['vertices'],'Blender count drift')
    row=dict(fine=after,coarse=before,angle=plan['angle'],thumb=uri(src/'after.png'))
    text=(X/'report/building.template').read_text().replace('__DATA__',json.dumps(row,default=conv,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    text=text.replace('__JS__',(X/'report/building.js').read_text())
    text=text.replace('__BACK_LABEL__','下载场景粗模' if local else '返回对照报告').replace('__ASSET__','Building.blend' if local else '建筑精修.blend').replace('__RIGHTS__','' if local else '原始照片按 CC BY 4.0 提供，')
    for k,v in dict(TITLE=name+' · '+plan['id'],BACK=back,COUNT=str(record['faces']),PANELS=str(plan['panels']),SIZE=' × '.join('%.2f'%p for p in record['dimensions']),CREDIT=credit).items():
        text=text.replace('__'+k+'__',html.escape(v))
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix('.tmp');tmp.write_text(text);tmp.replace(dest)
    return dict(faces=len(after['f']),bytes=dest.stat().st_size)
if __name__=='__main__':
    if sys.argv[1]=='--local':
        src=path_for(*sys.argv[2:4])/'agent'
        result=make_view(src,src/'Inspect.html',sys.argv[2],'../assembly/Scene.blend','本地航测影像，按原始数据授权使用',True)
        print(result);sys.exit(0)
    key,batch,folder=sys.argv[1:4]
    src=path_for(key,batch)/folder
    print(make_view(src,X/'reader_checks/tool-example.html','工具测试','../reading/index.html#'+key,load(X/'sources.json')[key][6]))
