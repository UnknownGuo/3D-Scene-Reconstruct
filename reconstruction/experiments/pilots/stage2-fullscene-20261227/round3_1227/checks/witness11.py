import bpy,sys,numpy as np,hashlib,json
from pathlib import Path
H=lambda b:hashlib.sha256(b).hexdigest();J=lambda x:json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();X=Path(__file__).resolve().parents[1];group,mode=sys.argv[sys.argv.index('--')+1:][:2];s=bpy.context.scene;site=s['site'];root=X/'attested'/group/site;root.mkdir(parents=True,exist_ok=True);out=root/(mode+'.json');assert not out.exists();seen={};stamp={};matcache={};obs={};total=0

def canon(x):
 if type(x) in (str,int,float,bool,type(None)):return x
 if isinstance(x,bpy.types.ID):return [x.bl_rna.name,x.name]
 if hasattr(x,'keys'):return dict((k,canon(x[k]))for k in sorted(x.keys())if k!='_RNA_UI')
 return [canon(y)for y in x]
d=X/mode/site;assert Path(bpy.data.filepath).resolve()==(d/'model.blend').resolve();source=d/'delta.json';raw=json.loads(source.read_text());expected={r['id']:r for r in raw['lamp']['records'] if r['changed']};assert s['r3_ledger']==H(source.read_bytes());special={}
def meta(x):
 out={k:canon(x[k])for k in sorted(x.keys())if k!='_RNA_UI'}
 if x==s:out['r3_ledger']='@verified_ledger'
 if 'r3_lamp'in out:
  item=json.loads(out['r3_lamp']);assert item==expected[item['id']];special[x.name]=item['prior_error_deg'];item['prior_error_deg']='@measured';out['r3_lamp']=item
 return out
def graph(g):
 ns=[]
 for n in sorted(g.nodes,key=lambda x:x.name):
  ports=[(t.identifier,canon(getattr(t,'default_value',None)))for t in n.inputs];pic=None
  if n.type=='TEX_IMAGE' and n.image:pic=[n.image.name,H(n.image.packed_file.data),n.image.colorspace_settings.name]
  flags={k:canon(getattr(n,k)) for k in ['operation','uv_map','attribute_name','domain','boolean','data_type','interpolation','extension','projection','is_active_output'] if hasattr(n,k)};ns.append([n.name,n.type,n.mute,flags,ports,pic,meta(n)])
 return H(J([ns,sorted([[l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier]for l in g.links])]))
def material(m):
 if not m:return None
 k=m.name
 if k not in matcache:matcache[k]=H(J([k,meta(m),list(m.diffuse_color),graph(m.node_tree)if m.node_tree else None]))
 return matcache[k]
def digest(m):
 k=m.as_pointer()
 if k in seen:return seen[k]
 h=hashlib.sha256(J([m.name,meta(m)]));a=[(m.vertices,'co','f4',3),(m.loops,'vertex_index','i4',1),(m.polygons,'loop_start','i4',1),(m.polygons,'loop_total','i4',1),(m.polygons,'material_index','i4',1),(m.polygons,'use_smooth','?',1)]
 for z in sorted(m.attributes,key=lambda x:x.name):
  if z.name.startswith('.')or z.name=='position':continue
  h.update(J([z.name,z.domain,z.data_type]));typed={'FLOAT':('value','f4',1),'FLOAT_VECTOR':('vector','f4',3),'BOOLEAN':('value','?',1),'INT':('value','i4',1),'FLOAT2':('vector','f4',2),'FLOAT_COLOR':('color','f4',4),'BYTE_COLOR':('color','f4',4)};assert z.data_type in typed,(m.name,z.data_type);a.append((z.data,*typed[z.data_type]))
 for seq,slot,dtype,n in a:
  u=np.empty(len(seq)*n,dtype=dtype);seq.foreach_get(slot,u);h.update(u.tobytes())
 seen[k]=h.hexdigest();return seen[k]
for layer in s.view_layers:
 bpy.context.window.view_layer=layer;layer.update();a={}
 for o in layer.objects:
  if o.type!='MESH':continue
  k=o['stable_id'];assert k not in a;total+=len(o.keys());a[k]=H(J([o.name,np.array(o.matrix_world).tolist(),meta(o),digest(o.data),[material(u.material)for u in o.material_slots],[(x.name,x.type,x.show_render,x.show_viewport,getattr(getattr(x,'node_group',None),'name',None))for x in o.modifiers],o.hide_render,o.hide_viewport,o.hide_get(view_layer=layer),sorted(c.name for c in o.users_collection)]))
 obs[layer.name]=a
ids=sorted(next(iter(obs.values())));assert all(sorted(x)==ids for x in obs.values());groups={g.name:graph(g)for g in bpy.data.node_groups if g.users};payload=dict(site=site,objects=len(ids),ids=ids,graphs=len(matcache)+len(groups),tags=total,layers=obs,layer_hashes={k:H(J(x))for k,x in obs.items()},scene=H(J(meta(s))),nodes=groups,materials=matcache,script=H(Path(__file__).read_bytes()));payload.update(special=special,blend=H(d.joinpath('model.blend').read_bytes()),ledger=H(source.read_bytes()));out.write_bytes(J(payload));print('COLD3',site,len(ids),H(out.read_bytes()),flush=True)