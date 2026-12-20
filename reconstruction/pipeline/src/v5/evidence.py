from core import *
def vote(s):
 out=folder(s);root=work(s);d,mp,c,dp,fs=geo(s);o,shape=properties(rect(s))
 old=np.load(root/'legacy_masks/votes.npz');p=old['xyz'];N=len(p);v=np.zeros((N,7),'u1');cap=v.copy();valid=np.zeros(N,'u1')
 ref=np.zeros((N,7,2),'u2');rows=[]
 for j,(n,f) in enumerate(fs.items()):
  key=out/'seg'/(Path(n).stem+'.npz');check(str(np.load(key)['input_sha'])==sha(d/'images'/n),'wrong image')
  w,h=f[-2:];dd=dets(s,n,'new')
  # Reference arm preserves 5 nonvehicle or 15 vehicle masks. The second arm removes caps.
  seen=Counter()
  for ob in dd:
   seen[ob['cid']]+=1;ob['cap5']=seen[ob['cid']]<=(15 if ob['cid']==7 else 5)
  full=masks((h,w),dd,False);partial=masks((h,w),dd)
  R,t,C,K,_,_=f;M=(K@R).astype('f');b=(K@t).astype('f')
  a=p@M.T+b;z=a[:,2];i=np.flatnonzero((z>0)&(a[:,0]>=0)&(a[:,1]>=0)&(a[:,0]<w*z)&(a[:,1]<h*z))
  x,y=np.floor(a[i,:2]/z[i,None]).astype(int).T;x=x.clip(0,w-1);y=y.clip(0,h-1)
  dep=depth(dp/(n+'.geometric.bin'))[y,x];ok=(dep>0)&(abs(dep-z[i])<=.6)
  i=i[ok];x=x[ok];y=y[ok];valid[i]+=1;hit=full[y,x];ch=partial[y,x]
  for k in range(7):
   q=i[hit&(1<<k)>0];cap[i[ch&(1<<k)>0],k]+=1
   for b0 in [0,1]:ref[q[v[q,k]==b0],k,b0]=j+1
   v[q,k]+=1
  rows.append([n,sha(key),len(dd),len(i)])
 l,score=winner(v);l0,_=winner(cap);aux=old['aux']
 assert np.array_equal(valid,old['valid']) or (valid!=old['valid']).sum()<=10
 def ground(l,extra=False):
  m=(np.isin(l,[2,5])|(extra&np.isin(aux,[2,5])))&~np.isin(l,[1,3,6,7])&~np.isin(aux,[3,6])
  return int((count(grid(p[:,:2],o),shape,m)>=3).sum())
 per=np.stack([count(grid(p[:,:2],o),shape,l==k) for k in range(1,8)],2)
 np.savez_compressed(out/'evidence.npz',labels=l,score=score,refs=ref,names=list(fs),per=per)
 r=dict(n=N,changed=(l0!=l).sum(),cap=np.bincount(l0,minlength=8),uncapped=np.bincount(l,minlength=8),anchors_min3_cap=ground(l0),anchors_min3_full=ground(l),anchors_with_aux=ground(l,True),frames=rows)
 save(out/'evidence.json',r);print(s,r['changed'],r['anchors_min3_cap'],r['anchors_min3_full'],r['anchors_with_aux'])
if __name__=='__main__':
 for s in sites:
  d,mp=mapping(s,work(s))
  while len(list((folder(s)/'seg').glob('*.npz')))<len(mp):
   import time,subprocess
   if subprocess.run(['tmux','has-session','-t','v5gd']).returncode:raise RuntimeError('segmentation unavailable')
   time.sleep(6)
  vote(s)
