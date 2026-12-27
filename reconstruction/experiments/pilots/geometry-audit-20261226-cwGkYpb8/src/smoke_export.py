"""Export readback copies only. The independent radio baseline is not a target."""
from foundation import *
from plyfile import PlyData,PlyElement
import xml.etree.ElementTree as ET
import re

def ply(path,v,f):
    a=np.empty(len(v),dtype=[(q,'<f4')for q in 'xyz'])
    for j,q in enumerate('xyz'):a[q]=v[:,j]
    t=np.empty(len(f),dtype=[('vertex_indices','<i4',(3,))]);t['vertex_indices']=f
    PlyData([PlyElement.describe(a,'vertex'),PlyElement.describe(t,'face')],text=False,byte_order='<').write(str(path))
    r=PlyData.read(str(path),known_list_len={'face':{'vertex_indices':3}})
    need(np.array_equal(v,np.column_stack([r['vertex'][i]for i in 'xyz'])) and np.array_equal(f,r['face']['vertex_indices']),'PLY roundtrip')
def export(folder,items,tag,offset=None):
    folder.mkdir(exist_ok=True,parents=True)
    xml=ET.Element('scene',version='2.1.0');meta={};arrays={}
    for material in sorted(set(r[2]['material_proxy']for r in items.values())):
        b=ET.SubElement(xml,'bsdf',type='itu-radio-material',id=material)
        ET.SubElement(b,'string',name='type',value=material)
        ET.SubElement(b,'float',name='thickness',value='0.10')
    for i,(uid,(v,f,record)) in enumerate(items.items()):
        need(len(v)>0 and np.isfinite(v).all()and f.min()>=0 and f.max()<len(v),'invalid source')
        key='sample%02d_'%i+re.sub('[^A-Za-z0-9_]','_',uid)
        name=key+'.ply';ply(folder/name,v,f)
        shape=ET.SubElement(xml,'shape',type='ply',id='mesh-'+key)
        ET.SubElement(shape,'string',name='filename',value=name)
        ET.SubElement(shape,'boolean',name='face_normals',value='true')
        ET.SubElement(shape,'ref',name='bsdf',id=record['material_proxy'])
        meta[key]=dict(record,uid=uid,file=name,sha256=digest(folder/name),vertices=len(v),triangles=len(f),bounds=[v.min(0),v.max(0)])
        arrays[key+'_v']=v;arrays[key+'_f']=f
    ET.indent(xml);ET.ElementTree(xml).write(folder/'scene.xml',encoding='utf-8',xml_declaration=True)
    np.savez_compressed(folder/'geometry.npz',**arrays)
    save(folder/'manifest.json',dict(source=tag,scope='isolated scene import test, no channel simulation',objects=meta,
         axes='local XYZ in m, Z up',add_offset_m=offset,material_source='proxy only',thickness_m=.1,unmeasured=['material','thickness','hidden support','ground outside the selected objects'],
         file_hash=digest(folder/'scene.xml'),geometry_hash=digest(folder/'geometry.npz'),installed_to_02=False))
def from_native(scene,dest,keys,mode='test'):
    layout=load(scene/'layout.json');proof=load(scene/'native.json');site=layout['site']
    need(proof['model_sha256']==digest(scene/'development.blend')and proof['radio_buffers_unchanged'],'native source changed')
    v=dict(np.load(scene/'native.npz'));tag={};found=set()
    for uid,s in layout['created'].items():
        if s['parent_id']not in keys or uid.split('.')[1]!=mode:continue
        need(s['source']=='inferred','unknown or placeholder not exported to the interface')
        role='metal' if s['component']=='service' else 'concrete'
        tag[uid]=(v[uid+'_v'],v[uid+'_f'],dict(source=s['source'],role=s['role'],material_proxy=role,parent=s['parent_id'],electromagnetic_clearance='not assessed'))
        found.add(s['parent_id'])
    need(set(keys)==found,('unavailable sample',keys,found))
    export(dest,tag,'private Blender readback '+proof['model_sha256'],load(ROOT/'batch'/site/'job.json')['offset'])
if __name__=='__main__':
    from_native(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:],os.environ.get('UNIT_PREFIX','test'))
