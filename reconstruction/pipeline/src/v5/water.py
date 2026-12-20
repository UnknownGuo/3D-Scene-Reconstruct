"""Independent per-view ray votes at candidate water levels. Do not infer a lake from a gap."""
from core import *
def shore(visible,wet,support,measured,z,level):
 # Weak, minority water votes must not displace a higher, depth-supported surface.
 return measured&(support>=3)&(z>level+.12)&(2*wet<visible)
def enclosed(region,valid,ras):
 # Only display infill surrounded on all sides by the same body. No new shoreline.
 visible,wet,clash,sam,ade,occ,support=ras.transpose(2,0,1)
 hole=ndi.binary_fill_holes(region,structure=np.ones((3,3),bool))&~region
 ids,n=ndi.label(hole,structure=np.ones((3,3),bool))
 bad=valid|(support>0)|(wet<3)|(sam<3)|(ade<2)|(occ>1)
 reject=np.bincount(ids[bad],minlength=n+1)>0
 return hole&~reject[ids]&(wet>clash)&(wet*2>=visible)
def run(s):
 out=folder(s);d,mp,cloud,dp,fs=geo(s);o,shape=properties(rect(s));g=dict(np.load(out/'grid.npz'));p=dict(np.load(out/'plane.npz'))
 z=p['z'];valid=p['good'];legacy=np.load(work(s)/'legacy_masks/surface.npz');trial=np.load(work(s)/'trial/surface.npz')
 levels=[];weak=[];zones=[]
 a=p['v'];basewet=(a[:,:,4]>=2)
 for mat in [legacy,trial]:
  for h in np.unique(mat['z'][mat['src']>0]):
   sel=(mat['src']>0)&(mat['z']==h);prev=next((i for i,v in enumerate(levels) if abs(float(h)-v)<.21),None)
   if prev is None:levels.append(float(h));weak.append(False);zones.append(sel)
   else:zones[prev]|=sel
 if not levels and basewet.sum()>=60:
  samples=valid&(ndi.distance_transform_edt(~basewet)<20)
  if samples.sum()>10:levels=[float(np.percentile(z[samples],12))];weak=[True];zones=[basewet.copy()]
 src=np.zeros(shape,'u1');level=np.full(shape,np.nan,'f');body=np.zeros(shape,'i');summary=[]
 un=(a[:,:,4]>0)&(a[:,:,4]*3>=a[:,:,2])&~valid
 new=(out/'evidence.npz').exists();diag={}
 for i,h in enumerate(levels):
  near=ndi.distance_transform_edt(~zones[i]);reg=(near<=max(32,min(150,np.sqrt(zones[i].sum())*.8)))|zones[i]
  xy=cellxy(reg,o);points=np.c_[xy,np.full(len(xy),h)]
  ar=np.zeros((len(xy),7),'u2');frames=[]
  for n,f in fs.items():
   uv,t,ok=project(points,f);idx=np.flatnonzero(ok&((f[2][2]-h)>.36*np.linalg.norm(f[2]-points,axis=1)))
   if not len(idx):continue
   x,y=uv[idx].astype(int).T;D=depth(dp/(n+'.geometric.bin'))[y,x];vis=(D==0)|(D>t[idx]-.62)
   w,ht=f[-2:];q=np.load(work(s)/'aux'/(Path(n).stem+'.npz'))['p'][:,y*128//ht,x*128//w]
   det=dets(s,n,'new' if new else 'legacy_masks');b=masks((ht,w),[a for a in det if a['cid'] in [6,7]],False)[y,x]
   sam=(b&32)>0;ade=q[5]>=140;clash=(q[0]>185)|(q[6]>170)|((b&64)>0)
   wet=(ade|sam)&~clash&vis
   if wet.sum()>10:frames.append([n,int(wet.sum())])
   ar[idx]+=np.stack([vis,wet,vis&clash,vis&sam,vis&ade,~vis,(D>0)&(abs(t[idx]-D)<.6)],1).astype('u2')
  ras=np.zeros((*shape,7),'u2');ras[reg]=ar;diag['body_'+str(i)]=ras
  vis,wet,clash,sam,ade,occ,support=ras.transpose(2,0,1)
  above=valid&(z>h+.47)
  mask=(wet>=2)&(wet*2>=vis)&(clash<2)&~above&(occ<=np.maximum(2,vis))
  # Disconnected, unsupported areas cannot inherit the level.
  mask=keep(mask,24);l,ncomp=ndi.label(mask);cnt=np.bincount(l[zones[i]],minlength=ncomp+1);cnt[0]=0
  mask&=(cnt[l]>=10)
  # Narrow gaps can close for display if observed on both sides and not contradicted.
  extra=ndi.binary_closing(mask,disk(2))&~mask&~above&(wet>=2)&(clash==0)
  shore_samples=ndi.binary_dilation(mask)&~mask&valid&(abs(z-h)<.5)
  yy,xx=np.where(shore_samples);values=[]
  if len(xx):
   secs=(np.arctan2(yy-yy.mean(),xx-xx.mean())*4/np.pi).astype(int)
   values=[float(np.median(z[yy[secs==k],xx[secs==k]])) for k in np.unique(secs) if (secs==k).sum()>=8]
  consistent=len(values)>=3 and np.ptp(values)<=.45 and not weak[i] and (mask&valid&(abs(z-h)<.5)).sum()>30
  # Existing seeds were already independently projected in RC5, but are development evidence only.
  supplement=zones[i]&~above&(wet>=2)&(clash<2)&~mask if not weak[i] else np.zeros(shape,bool)
  # Additional, separately inventoried display-only patch: at least two direct masks,
  # no contradictory measured ground, contiguous and no support for a foreground object.
  direct=(sam>=2)&(wet>=2)&~above&~(valid&(abs(z-h)>.6))&(occ<=1)&(support<2)&(clash<=2)
  direct=keep(direct,48)
  use=(mask|extra|supplement|direct)&(src==0)
  use&=(wet>=2)&~shore(vis,wet,support,valid,z,h)
  if consistent:use|=enclosed(use,valid,ras)&(src==0)
  src[use]=4;src[use&mask&consistent]=2;level[use]=h;body[use]=i+1
  un|=(wet>=1)&(wet*3>=vis)&~valid&(clash==0)
  summary.append(dict(number=i+1,level=h,temporary=not consistent,n=use.sum(),multi=(mask&use).sum(),secondary_only=(direct&~mask&use).sum(),edges=values,views=frames,independent_height=False))
 un&=src==0
 np.savez_compressed(out/'water.npz',w=src,level=level,body=body,un=un,**diag)
 save(out/'water.json',dict(new=new,bodies=summary));print(s,np.bincount(src.ravel(),minlength=5),[(q['level'],len(q['views']),q['multi']) for q in summary])
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
