from vote3d import *
def check_b():
 root=work('b_block');d,mp=mapping('b_block',root);rec=pc.Reconstruction(str(d/'sparse'));ims={i.name:i for i in rec.images.values()}
 a=load(root/'spot.json');ans=[];x,X,y,Y=rect('b_block');xy=np.mgrid[x+.25:X:.5,y+.25:Y:.5].reshape(2,-1).T
 overlays=[]
 for z in [-5,-3,0,2,4]:
  p=np.c_[xy,np.full(len(xy),z)];count=np.zeros(len(p),'i');rows={}
  for i in a:
   if i['cid']!=6:continue
   n=i['n'];f=frame(ims[n]);q=np.load(root/'seg'/(Path(n).stem+'.npz'));h,w=q['rgb_shape'][:2];a0=masks((h,w),json.loads(str(q['dets'])))
   uv,_,ok=project(p,f);idx=np.where(ok)[0];u,v=uv[ok].astype(int).T;g=idx[(a0[v,u]&32)>0]
   count[g]+=1;rows[n]=len(g)
  ans.append(dict(z=z,views=rows,overlap_cells=int((count>=2).sum())))
 print(ans);save(root/'water_screen.json',ans)
if __name__=='__main__':check_b()
