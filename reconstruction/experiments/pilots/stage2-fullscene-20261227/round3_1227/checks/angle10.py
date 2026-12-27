import bpy,sys,math,json,numpy as np,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1];dest=sys.argv[sys.argv.index('--')+1];s=bpy.context.scene['site'];d=X/'matched9'/s;L=lambda p:json.loads(p.read_text());H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();q=L(d/'delta.json');src=Path(bpy.data.filepath);assert H(src)==L(Path('assembled_d5',s,'proof.json'))['sha']['blend'];fleet={u['id']:u for u in L(Path('seat_v5',s,'patch.json'))['extras']}
def readAll():
 sc=bpy.context.scene;vl=sc.view_layers[0];vl.update();out={};assert sc['site']==s
 for u in q['lamp']['records']:
  key=u['id'];o=vl.objects[key];m=o.data;M=np.array(o.matrix_world);v=np.empty((len(m.vertices),3),'f4');m.vertices.foreach_get('co',v.ravel());xyz=v.astype('f8')@M[:3,:3].T+M[:3,3];f=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',f);out[key]=(xyz,f)
 return out
A=readAll();bpy.ops.wm.open_mainfile(filepath=str(d/'model.blend'),load_ui=False,use_scripts=False);B=readAll();assert set(A)==set(B);rows={}
def geom(v,foot,sl,tan):
 z=(v[:,2].max()-v[:,2])/sl;rim=v[(z>.29)&(z<.39),:2];ctr=(np.max(rim,0)+np.min(rim,0))/2;bar=v[(z>1.13)&(z<1.26),:2]-ctr;tips=bar[np.linalg.norm(bar,axis=1)>.315*sl];assert len(tips)>=4;_,_,R=np.linalg.svd(tips,full_matrices=False);t=R[0];return float(np.rad2deg(np.arctan2(abs(t[0]*tan[1]-t[1]*tan[0]),abs(t@tan)))),ctr-foot[:2]
for u in q['lamp']['records']:
 key=u['id'];a,f=A[key];b,g=B[key];same=np.array_equal(a,b);row=rows[key]=dict(same=same,z_equal=np.array_equal(a[:,2],b[:,2]),faces_equal=np.array_equal(f,g),base_equal=same)
 if not u['changed']:continue
 scale=float(fleet[key]['evidence']['fit']['scale']);foot=np.asarray(fleet[key]['feet_xyz'][0]);bottom=a[:,2]<=foot[2]+1.05*scale;assert np.count_nonzero(bottom)>0;N=np.asarray(u['road']['normal']);T=np.asarray(u['road']['tangent']);da,x0=geom(a,foot,scale,T);db,x1=geom(b,foot,scale,T);axis=float(np.degrees(np.arccos(np.clip(x1@N/np.linalg.norm(x1),-1,1))));counter=geom(b,foot,scale,N)[0];mesh=d/'pair'/(key+'.npz');ref=np.load(mesh);row.update(base_equal=np.array_equal(a[bottom],b[bottom]),angle_before=da,angle_after=db,axis_error=axis,roadward=float((x1-x0)@N),rt_verified=np.array_equal(b.astype('f4'),ref['v']) and np.array_equal(g,ref['f'].ravel()),turned_veto=bool(counter>.1),quarterturn_error=counter,pair=H(mesh))
p=X/'review10/heading'/dest/(s+'.json');p.parent.mkdir(parents=True,exist_ok=True);data={'site':s,'rows':rows,'source':H(__file__),'from':H(src),'to':H(d/'model.blend'),'delta':H(d/'delta.json')};
with p.open('x')as fil:json.dump(data,fil,indent=1)
print('HEADING',s,len(rows),sum(not x['same']for x in rows.values()))
