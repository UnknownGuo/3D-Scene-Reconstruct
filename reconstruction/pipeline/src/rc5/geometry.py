from common import *
import pycolmap as pc
def frame(im):
 pose=im.cam_from_world();c=im.camera
 R=pose.rotation.matrix();t=pose.translation;C=camcenter(R,t)
 check(np.max(abs(C-pose.inverse().translation))<1e-6,'camera transform')
 check(c.model_name=='PINHOLE','undistorted only')
 return R,t,C,c.calibration_matrix(),c.width,c.height
def project(x,f):
 R,t,C,K,w,h=f
 a=x@R.T+t;z=a[:,2];u=a[:,:2]*K.diagonal()[:2]/np.maximum(z[:,None],1.e-6)+K[:2,2]
 ok=(z>0)&(u[:,0]>=0)&(u[:,0]<w)&(u[:,1]>=0)&(u[:,1]<h)
 return u,z,ok
def depth(p):
 with open(p,'rb') as f:
  # The 128-byte header probe may read less than 128 bytes on tiny maps.
  h=f.read(128).split(b'&',3);check(len(h)==4,'short header')
  w,j,c=map(int,h[:3]);check(w>0 and j>0 and c==1,'depth shape')
  start=f.tell()-len(h[3])
  check(os.fstat(f.fileno()).st_size==start+w*j*np.dtype('<f4').itemsize,'depth length')
  f.seek(start)
  values=np.fromfile(f,'<f4',count=w*j).reshape(j,w)
  check(np.isfinite(values).all(),'non-finite depth')
  return values
def align(A,B):
 u,d,v=np.linalg.svd((B-B.mean(0)).T@(A-A.mean(0)))
 e=np.array([1.,1.,np.sign(np.linalg.det(u@v))]);R=(u*e)@v
 sc=d@e/np.square(A-A.mean(0)).sum()
 return sc,R,B.mean(0)-sc*R@A.mean(0)
def errors(delta):
 return {k:quant(v) for k,v in zip(('x','y','z','xy','xyz'),[*abs(delta.T),np.linalg.norm(delta[:,:2],axis=1),np.linalg.norm(delta,axis=1)])}
def metric(s):
 root=work(s); d,mp,_,dp=dense(s,root)
 rec=pc.Reconstruction(str(d/'sparse'));ims={im.name:im for im in rec.images.values()}
 check(set(ims)==mp.keys(),'unbound camera')
 m=model(s);md={a['rel_path']:a for a in csv.DictReader(open(P/'runs/meta'/('estate_meta.csv' if s=='b_block' else s+'_meta.csv')))}
 rows=[];flags=Counter();group=defaultdict(list)
 for n in sorted(mp):
  a=m[mp[n]];mt=md[a['rel_path']];flags[mt['rtk_flag']]+=1
  R,t,C,K,w,h=frame(ims[n]);D=depth(dp/(n+'.geometric.bin'))
  check(D.shape==(h,w) and np.isfinite(D).all(),'depth image mismatch')
  ref=np.array([a[k] for k in ('x','y','rel_alt')],float);check(np.isfinite(ref).all(),'missing RTK')
  group[mt['batch']].append(float(mt['abs_alt'])-ref[-1])
  rows.append(dict(name=n,key=mp[n],strip=mt['batch'],ref=ref,center=C,incorrect=-R@t,valid=float((D>0).mean()),R=R,t=t,K=K,shape=[h,w]))
 A=np.array([q['center'] for q in rows]);B=np.array([q['ref'] for q in rows])
 old=np.linalg.norm((np.array([q['incorrect'] for q in rows])-B)[:,:2],axis=1)
 variants={}
 for label,test in [('sorted_fourth',np.arange(len(A))%4==0),('east',B[:,0]>=np.quantile(B[:,0],.8)),('north',B[:,1]>=np.quantile(B[:,1],.8)),('high',B[:,2]>=np.quantile(B[:,2],.8))]+[(x,np.array([q['strip']==x for q in rows])) for x in group]:
  if (~test).sum()<6:continue
  sc,R,t=align(A[~test],B[~test]);diff=sc*A[test]@R.T+t-B[test]
  variants[label]=dict(names=np.array(sorted(mp))[test],err=errors(diff),residual=diff)
 split=load(root/'split.json');cand=split['candidate'];directions=[[round(float(q['pitch'])) for q in cand[i:i+5]] for i in range(0,len(cand),5)]
 x,X,y,Y=rect(s);g=np.mgrid[x:X:30,y:Y:30].reshape(2,-1).T+15
 from scipy.spatial import cKDTree
 dist=cKDTree(A[:,:2]).query(g)[0]
 rep=dict(site=s,registered=len(A),original=len(m),weak_centres_gt30=g[dist>30],model=errors(A-B),flags=flags,abs_minus_relative={b:quant(v) for b,v in group.items()},wrong_xy_gt30=(old>30).sum(),correct_xy_gt30=(np.linalg.norm((A-B)[:,:2],axis=1)>30).sum(),original_fit=load(base(s)/'t05_r1/alignment.json'),candidates_pitch=directions,variants=variants,frames=rows)
 save(root/'geometry.json',rep)
 print(s,rep['wrong_xy_gt30'],rep['correct_xy_gt30'],flags,'xy',rep['model']['xy'],'sorted withheld',variants['sorted_fourth']['err'],'metadata candidate pitch',directions,flush=True)
if __name__=='__main__':
 for s in SITES:metric(s)
