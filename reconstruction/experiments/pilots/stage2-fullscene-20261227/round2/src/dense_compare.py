from core import *
import pycolmap as pc,sys
from scipy.spatial import cKDTree
from plyfile import PlyData
q=Path(sys.argv[1]).resolve();proof=load(q/'proof.json');s=proof['site'];base=PIPE/'outdoor/jobs'/s/'first'
record=load(q/'source.json');oldplan,newplan=[load(d/'dense_plan.json')for d in (base,q)]
req(sha(base/'source.json')==proof['source_sha'] and record==load(base/'source.json'),'source drift')
req(all(oldplan[k]==newplan[k]for k in ('binary','algorithm','source','dim','numsrc','iterations','samples')),'dense drift');names={z['name'] for z in record['files'] if z['role']=='model'};req(set(newplan['images'])==names,'alien images')
def inspect(d):
 m=pc.Reconstruction(d/'metric');cam={m.images[i].name:m.images[i].projection_center() for i in m.reg_image_ids()};dp=load(d/'depth.json');cloud=d/'mvs/fused.ply';q=load(d/'fusion.json');req(sha(cloud)==q['cloud']and q['params']==sha(d/'dense_plan.json'),'fusion changed');x=PlyData.read(cloud)['vertex'];req(x.count==q['points'],'wrong data size');a=np.column_stack([x[k] for k in 'xyz']).astype(float);req(np.isfinite(a).all(),'invalid fusion');return cam,dp,q,a
old,od,of,a=inspect(base);new,nd,nf,b=inspect(q);nominal=set(old)&set(new);deltas=np.array([new[x]-old[x]for x in sorted(nominal)]);oldz={t['name']:t for t in od['frames']};m=0;changed=[]
req(len(nd['frames'])==len({x['name']for x in nd['frames']}),'duplicate depth')
for v in nd['frames']:
 im=v['name'];req(im in names,'split violation');req(all(sha(q/'mvs/stereo'/layer/(im+'.geometric.bin'))==v[k] for layer,k in [('normal_maps','n_sha'),('depth_maps','z_sha')]),'depth changed');m+=1
 if v['z_sha']!=oldz[im]['z_sha']or v['n_sha']!=oldz[im]['n_sha']:changed.append(im)
def distances(x,y):return total(cKDTree(y).query(x,workers=2)[0])
result=dict(site=s,input_match=True,modeling=proof['model'],registered=len(new),lost=sorted(set(old)-set(new)),added=sorted(set(new)-set(old)),pose_delta_m=total(np.linalg.norm(deltas,axis=1)),xy_delta_m=total(np.linalg.norm(deltas[:,:2],axis=1)),z_delta_m=total(abs(deltas[:,2])),verified_maps=m,changed_maps=changed,old_points=of['points'],new_points=nf['points'],equal_fused=of['cloud']==nf['cloud'],old_valid=od['valid_fraction'],new_valid=nd['valid_fraction'],nn_new_to_old_m=distances(b,a),nn_old_to_new_m=distances(a,b),old_sha=of['cloud'],new_sha=nf['cloud'],scope='shared acquisition and positioning; reproducibility only, not absolute accuracy')
save(q/'dense-comparison.json',result);print(result['pose_delta_m'],result['old_points'],result['new_points'],len(changed),result['nn_new_to_old_m'])
