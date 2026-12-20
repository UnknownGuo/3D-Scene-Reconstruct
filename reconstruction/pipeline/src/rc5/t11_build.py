import bpy,sys,os,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from common import *
def build(s,out):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.
 x,X,y,Y=rect(s);offset=np.array([x,y,0.])
 scene['status']='FAILED DEVELOPMENT PREVIEW';scene['site']=s;scene['axis']='X east / Y north / Z up / metres';scene['vertical']='DJI relative altitude, not orthometric'
 scene['local_to_flight_translation_m']=offset.tolist();scene['flight_to_local_translation_m']=(-offset).tolist()
 scene['frame_definition']='B local audit XY' if s=='b_block' else 'tangent XY'
 if 'local_origin_latlon' in freeze(s):scene['geographic_origin']=freeze(s)['local_origin_latlon']
 w=dict(np.load(out/'surface.npz'));d=np.load(out/'terrain.npz');objs=load(out/'objects.json')['objects']
 mats={};groups={};templates={}
 def layer(name):
  if name not in groups:
   g=bpy.data.collections.new(name);scene.collection.children.link(g);groups[name]=g
  return groups[name]
 def mesh(label,v,f):
  me=bpy.data.meshes.new(label);me.from_pydata(v,[],f);me.update();return me
 def add(name,group,me,cls,source,evidence,loc=(0,0,0),entity=None):
  ob=bpy.data.objects.new(name,me);layer(group).objects.link(ob);ob.location=loc
  ob['entity']=entity or name;ob['uid']=name;ob['cls']=cls;ob['source']=source;ob['evidence']=evidence;ob['sha256']=proof[evidence.split('#')[0]]
  rgb={'water':(.07,.42,.8),'terrain':(.44,.41,.32),'vegetation':(.38,.56,.14),'building':(.83,.48,.24),'vehicle':(.82,.09,.04),'tree':(.06,.38,.13),'trunk':(.25,.15,.05)}[cls]
  if source=='placeholder':rgb=(.85,.2,.62)
  if source=='inferred' and cls=='terrain':rgb=(.64,.59,.43)
  if group not in mats:
   mat=bpy.data.materials.new(group);mat.diffuse_color=(*rgb,1);mats[group]=mat
  if not me.materials:me.materials.append(mats[group])
  ob.color=(*rgb,1);return ob
 proof={k:sha(out/k) for k in ['surface.npz','terrain.npz','objects.json','votes.npz']}
 scene['evidence_sha256']=json.dumps(proof)
 for group in ['Objects.Building','Objects.Vehicle','Objects.Tree','Terrain.Placeholder','Water.Placeholder']:layer(group)
 # Shared corner heights across observed/inferred boundaries. No faces over unsupported cells.
 for name,src,z,ev in [('Terrain',d['src'],d['z'],'terrain.npz'),('Water',w['src'],w['z'],'surface.npz')]:
  H,W=z.shape
  for code,tag in [(1,'Observed'),(2,'Inferred'),(3,'Vegetation'),(4,'Placeholder')]:
   cells=np.argwhere(src==code)
   if not len(cells):continue
   for part,start in enumerate(range(0,len(cells),16000)):
    data=cells[start:start+16000];verts=[];faces=[];lut={}
    for i,j in data.tolist():
     f=[]
     for xx,yy in [(j,i),(j+1,i),(j+1,i+1),(j,i+1)]:
      key=(xx,yy,int(w['body'][i,j]) if name=='Water' else 0)
      if key not in lut:
       if name=='Water':h=z[i,j]
       else:
        a=np.s_[max(0,yy-1):yy+1,max(0,xx-1):xx+1];b=src[a]
        keep=(b==1)|(b==2)
        h=np.mean(z[a][keep]) if keep.any() else np.mean(z[a][b>0])
       check(math.isfinite(float(h)),"non-finite corner");lut[key]=len(verts);verts.append((xx*.5,yy*.5,float(h)))
      f.append(lut[key])
     faces.append(f)
    typ='vegetation' if code==3 else name.lower();group=name+'.'+tag
    ob=add(group+'.'+str(part),group,mesh(group,verts,faces),typ,tag.lower(),ev+'#'+str(code))
    if name=='Water':ob['height_source']='inferred'
 def ellipsoid(name,radii):
  verts=[];faces=[];m=14
  for i in range(1,8):
   a=np.pi*i/8
   for j in range(m):
    b=2*np.pi*j/m;verts.append((radii[0]*math.sin(a)*math.cos(b),radii[1]*math.sin(a)*math.sin(b),radii[2]*math.cos(a)))
  verts.extend([(0,0,radii[2]),(0,0,-radii[2])])
  for j in range(m):
   k=(j+1)%m
   faces.extend([(7*m,j,k),(7*m+1,k+6*m,j+6*m)])
   for i in range(6):
    n=i*m;faces.append([j+n,j+n+m,k+n+m,k+n])
  return mesh(name,verts,faces)
 for q in objs:
  typ=q['cls'];key=q['id'];ev='objects.json#'+key;u,v=np.array(q['center'])-offset[:2];lo=q['ground']
  if typ=='building':
   coords=set(map(tuple,q['cells']));verts=[];faces=[];lut={}
   def put(i,j,b):
    k=(i,j,b)
    if k not in lut:
     lut[k]=len(verts);verts.append((j*.5-u,i*.5-v,q['top']-lo if b else 0))
    return lut[k]
   for i,j in sorted(coords):
    corners=[(i,j),(i,j+1),(i+1,j+1),(i+1,j)]
    a=[put(*c,0) for c in corners];b=[put(*c,1) for c in corners]
    faces.extend([a[::-1],b])
    for k,ng in enumerate([(i-1,j),(i,j+1),(i+1,j),(i,j-1)]):
     if ng not in coords:
      m=(k+1)%4;faces.append([a[k],a[m],b[m],b[k]])
   ob=add(key,'Objects.Building',mesh(key,verts,faces),typ,q['source'],ev,(u,v,lo))
  elif typ=='tree':
   mid=(q['top']+q['crown_base'])/2
   ob=add(key,'Objects.Tree',ellipsoid(key,[t/2 for t in q['extent']]+[q['top']-mid]),typ,q['source'],ev,(u,v,mid))
   trunk=add(key+'.stem','Objects.Tree',ellipsoid(key+'stem',[.14,.14,(mid-lo)*.5]),'trunk','inferred',ev,(0,0,(lo-mid)*.5),key);trunk.parent=ob
  else:
   kind=q['template'];p=P/'assets/vehicles'/(kind+'.npz');check(sha(p)==q['digest'],'changed template')
   if kind not in templates:
    a=np.load(p);templates[kind]=mesh(kind,a['v'].tolist(),a['f'].tolist())
   ob=add(key,'Objects.Vehicle',templates[kind],typ,q['source'],ev,(u,v,lo));ob.rotation_euler.z=math.radians(q['yaw']);ob['template']=kind;ob['wheel_residual_m']=q['hover']
  ob['frames']=json.dumps(q['frames'],ensure_ascii=False);ob['support']=q['support']
 bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(out/'UNACCEPTED.blend'),compress=True)
if __name__=='__main__':
 s,b,mode=sys.argv[-3:];build(s,work(s,b)/mode)
