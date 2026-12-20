"""Read-only checks on historical output. Never use historical acceptance queues."""
from t10_objects import *
def check_site(s):
 r=base(s);obj=load(r/'t10_objects.json');v=obj['vehicles'];b=obj['buildings']
 pairs=vehicle_overlap([dict(id=q['id'],center=q['centre_xy'],dims=q['size_m'],yaw=q['yaw_deg'],z=q['bottom_z']) for q in v])
 gaps=[];moved=[];flipped=[];missing=[]
 for q in b:
  m=np.unpackbits(np.frombuffer(bytes.fromhex(q['mask_hex']),np.uint8),count=q['mask_h']*q['mask_w']).reshape(q['mask_h'],q['mask_w'])
  ids,k=nd.label(m,np.ones((3,3)))
  if k>1:
   sizes=np.bincount(ids.ravel());j=1+np.argmax(sizes[1:]);dis=nd.distance_transform_edt(ids!=j)
   gaps.append([q['id'],k,float(np.max([np.min(dis[ids==i]) for i in range(1,k+1) if i!=j]))*.5])
  if q['mask_cells_xy0']!=q['bbox_xy_m'][::2]:moved.append(q['id'])
  if q['ground_z'] is None:
   missing.append(q['id'])
   if q['roof_z']<=0:flipped.append(q['id'])
 w=load(r/'t09_backtest.json')['windows']
 d=np.load(r/'t09_dtm.npz');wa=np.load(r/'t08_fused_raster.npz')
 def mixed(x):
  y=np.stack([x[:-1,:-1],x[1:,:-1],x[:-1,1:],x[1:,1:]])
  return ((y.min(0)>0)&(y.max(0)!=y.min(0))).sum()
 water=wa['raster'];j=load(r/'t11_verify.json')
 v4=sorted((r/'t07_r4/seg').glob('*.npz'));peaks=[];repeat=[]
 for f in v4:
  a=np.load(f);peaks.append([a['pw'].max(),a['pv'].max()])
  det=json.loads(str(a['dets']));layers={}
  for q in det:
   if 'mask' not in q:continue
   c=q['cid'];m=q['mask'];x,y,h,k=[m[i] for i in 'xyhw']
   if c not in layers:layers[c]=np.zeros(a['pw'].shape,'u1')
   layers[c][y:y+h,x:x+k]+=unpack(m)
  repeat.append(sum((a>1).sum() for a in layers.values()))
 verdict=dict(site=s,cars=len(v),longest=max([[i['size_m'][0],i['id']] for i in v],default=None),pairs=pairs,moved=moved,missing=missing,flipped=flipped,multi=gaps,windows=len(w),nonfinite=sum(not np.isfinite(i['p90_err_m']) for i in w),terrain_mixed=mixed(d['src']),water_mixed=mixed(np.where(water<3,water,0)),lost_placeholder=(water==4).sum(),edited=j.get('moved_object'),aux_peak=np.max(peaks,0),frames=len(v4),repeated_masks=np.count_nonzero(repeat),t13_missing=[n for n in ('T08','T09','T10','T11') if not list((r/'t13_rerun').glob(n.lower()+'*'))])
 save(work(s)/'v4_failures.json',verdict);print(s,[(k,len(v) if isinstance(v,list) and k!='longest' else v) for k,v in verdict.items()])
if __name__=='__main__':
 for s in SITES:check_site(s)
