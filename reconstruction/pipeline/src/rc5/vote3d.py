"""Deduplicate votes per image/point/class, keep the two first witnesses of each winner."""
from geometry import *
from macro7 import validate_detections, disabled_channels, VOCAB
import cv2
def unpack(m):
 return np.unpackbits(np.frombuffer(bytes.fromhex(m['data']),np.uint8),count=m['h']*m['w']).reshape(m['h'],m['w'])
def masks(shape,dets,cap=True,*,name=None):
 validate_detections(shape,dets,name)
 a=np.zeros(shape,np.uint8)
 for q in dets:
  if 'mask' not in q or (cap and not q.get('cap5',True)):continue
  m=q['mask'];x,y,w,h=[m[k] for k in 'xywh']
  a[y:y+h,x:x+w]|=unpack(m)<<(q['cid']-1)
 return a
def winner(v):
 best=v.argmax(1);n=v[np.arange(len(v)),best]
 ok=(n>=2)&((v==n[:,None]).sum(1)==1)
 return np.where(ok,best+1,0).astype('u1'),np.where(ok,n,0)
def frame_data(root,n,shape,seg):
 stem=Path(n).stem+'.npz'
 q=np.load(root/'aux'/stem);p=q['p']
 a=np.load(seg/stem);check(str(a['name'])==n and tuple(a['rgb_shape'][:2])==shape,'image binding')
 dd=json.loads(str(a['dets']))
 p[disabled_channels(VOCAB)]=0
 return masks(shape,dd,name=n),masks(shape,[t for t in dd if t['cid']==1 and t['score']>=.45],name=n),p
def run(s,mode='trial',batch='rc5-dev'):
 root=work(s,batch);d,mp,c,dp=dense(s,root)
 out=root/mode;out.mkdir(exist_ok=True);seg=root/'seg'
 if mode=='legacy_masks':
  check(batch=='rc5-dev','no legacy inputs');seg=base(s)/'t07_r4/seg'
 names=sorted(mp)
 if mode=='trial':
  sp=load(root/'split.json');names=sp['dev']+sp['extra']
 check(len(set(mp[n] for n in names))==len(names),'duplicate view')
 rec=pc.Reconstruction(str(d/'sparse'));ims={i.name:i for i in rec.images.values()}
 p=cloud_xyz(c);ii=np.where(roi(p,rect(s)))[0];p=np.ascontiguousarray(p[ii]);N=len(p)
 v=np.zeros((N,7),'u1');wide=v.copy();aux=v.copy();valid=np.zeros(N,'u1');low=valid.copy();inv=valid.copy()
 refs=np.zeros((N,7,2),'u2');arefs=np.zeros_like(refs)
 report=[];t0=time.time()
 def cast(arr,idx,k,j,witness=None):
  if witness is not None:
   for col in (0,1):
    jj=idx[arr[idx,k]==col];witness[jj,k,col]=j+1
  arr[idx,k]+=1
 for j,n in enumerate(names):
  f=frame(ims[n]);h,w=f[-1],f[-2];D=depth(dp/(n+'.geometric.bin'))
  A,H,B=frame_data(root,n,(h,w),seg)
  R,t,C,K,_,_=f;M=(K@R).astype('f');b=(K@t).astype('f')
  a=p@M.T+b;z=a[:,2];i=np.where((z>0)&(a[:,0]>=0)&(a[:,1]>=0)&(a[:,0]<w*z)&(a[:,1]<h*z))[0]
  x,y=np.floor(a[i,:2]/z[i,None]).astype(int).T
  good=(x<w)&(y<h);i,x,y=i[good],x[good],y[good]
  q=D[y,x];err=abs(q-z[i]);inv[i[q<=0]]+=1
  ok=(q>0)&(err<=.60);ok3=(q>0)&(err<=3)
  hit=A[y,x];valid[i[ok]]+=1
  low[i[ok&(hit&1!=0)&(H[y,x]==0)]]+=1
  u=i[ok];v2=B[:,y[ok]*B.shape[1]//h,x[ok]*B.shape[2]//w]
  for k in range(7):
   yes=(hit&(1<<k))!=0
   cast(v,i[ok&yes],k,j,refs);cast(wide,i[ok3&yes],k,j)
   cast(aux,u[v2[k]>=140],k,j,arefs)
  report.append(dict(name=n,projected=len(i),invalid=(q<=0).sum(),accepted=len(u),wide=ok3.sum(),depth_discrepancy=quant(err[q>0][::20])))
  if j%20==0:print(s,mode,j,len(names),round(time.time()-t0,1),flush=True)
 lab,num=winner(v);b0,bn=winner(aux);w0,wn=winner(wide)
 counts=lambda a:np.bincount(a,minlength=8)
 recs=dict(site=s,mode=mode,points=N,frames=len(names),strict=counts(lab),wide=counts(w0),aux=counts(b0),changed=(lab!=w0).sum(),low_only_support=((lab==1)&(low==v[:,0])).sum(),disagreement=((lab!=0)&(b0!=0)&(lab!=b0)).sum(),seconds=time.time()-t0)
 for k in (5,6):
  extra=v.copy();extra[:,k]=np.maximum(v[:,k],aux[:,k])
  recs['aux_max_'+str(k+1)]=counts(winner(extra)[0])
 save(out/'summary.json',dict(recs,per_frame=report))
 np.savez(out/'votes.npz',xyz=p,indices=ii,lab=lab,num=num,aux=b0,an=bn,wide=w0,valid=valid,invalid=inv,low=low,votes=v,bvotes=aux,ref=refs,aref=arefs,names=names)
 print(recs,flush=True)
if __name__=='__main__':
 for site in sys.argv[2:] or SITES:run(site,sys.argv[1])
