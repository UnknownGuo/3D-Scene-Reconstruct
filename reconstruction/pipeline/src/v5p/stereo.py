"""Deterministic vertical plane sweep over registered views. No fitted model parameters."""
import sys,json,numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
P=Path(__file__).resolve().parents[2]
CFG=json.loads((P/'configs/v5p/study.json').read_text())['stereo']
sites=('b_block','village_farm','reservoir')
device='cuda'
def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
@torch.inference_mode()
def examine(site):
    assert site in sites
    out=P/'runs'/site/'v5-01p'
    A=np.load(out/'gap_sources.npz')
    raw=np.load(out/'grey.npy')
    n,h,w=raw.shape;assert len(A['names'])==n
    photo=tensor(raw).reshape(1,1,n*h,w)
    mats=tensor(A['mats'])
    chosen=torch.as_tensor(A['indices'],device=device)
    valid=torch.as_tensor(A['active'],device=device)
    rays=F.normalize(tensor(A['centres'])[chosen]-tensor(A['xyz'])[:,None,:],dim=-1)
    K=chosen.shape[1]
    a,b=torch.triu_indices(K,K,1,device=device)
    angles=torch.rad2deg(torch.acos((rays[:,a]*rays[:,b]).sum(-1).clamp(-1,1)))
    allowed=(angles>CFG['min_angle_deg'])&(angles<CFG['max_angle_deg'])
    allowed&=valid[:,a]&valid[:,b]
    R=4;spacing=.135;step=.125
    y,x=np.mgrid[-R:R+1,-R:R+1];r=x.size
    dh=np.arange(-CFG['range_m'],CFG['range_m']+.5*step,step)
    H=len(dh);axis=tensor(dh)
    patch=np.zeros((H,r,3),'f')
    patch[:,:,0]=x.ravel()*spacing;patch[:,:,1]=y.ravel()*spacing;patch[:,:,2]=dh[:,None]
    broad=patch.copy();broad[:,:,:2]*=2.
    delta=tensor(np.concatenate([patch,broad],axis=1).reshape(-1,3))
    anchors=tensor(A['xyz'])
    batch=128;results=[];curves=[]
    # grid_sample interpolates at nominal sensor centres (integer pixel + 0.5).
    for start in range(0,len(chosen),batch):
        ix=slice(start,start+batch);ids=chosen[ix];m=mats[ids];B=len(m)
        centre=(m[:,:,:,:3]@anchors[ix,None,:,None]).squeeze(-1)+m[:,:,:,3]
        q=delta@m[:,:,:,:3].reshape(-1,3,3).transpose(1,2)
        q+=centre.reshape(-1,1,3)
        xy=q[:,:,:2]/q[:,:,2,None].clamp_min(1.)
        good=(xy[...,0]>1)&(xy[...,0]<w-1)&(xy[...,1]>1)&(xy[...,1]<h-1)&(q[...,2]>0)
        okay=good.view(B,K,H,2,r).all(-1)
        xy[:,:,0]=xy[:,:,0]*(2./w)-1.
        xy[:,:,1]=(xy[:,:,1]+ids.reshape(-1,1)*h)*(2./(h*n))-1.
        patches=F.grid_sample(photo,xy.reshape(1,B*K,H*2*r,2),align_corners=False,mode='bilinear').view(B,K,H,2,r)
        patches-=patches.mean(-1,keepdim=True)
        mag=patches.square().sum(-1).sqrt().clamp_min(.01)
        okay&=mag>2.5*np.sqrt(r)
        patches/=mag[...,None]
        normalized=patches.permute(0,2,3,1,4)
        corr=normalized@normalized.transpose(-1,-2)
        corr=corr[:,:,:,a,b]
        corr=.49*corr[:,:,0]+.51*corr[:,:,1]-.10*(corr[:,:,0]-corr[:,:,1]).abs()
        good_mask=okay.all(-1)
        valid_pairs=(good_mask[:,a]&good_mask[:,b]&allowed[ix,:,None]).transpose(1,2)
        corr.masked_fill_(~valid_pairs,-1.)
        top,idx=torch.topk(corr,3,-1)
        strength=top.clamp_min(0)
        score=strength@tensor([.83,.12,.05])
        curves.append(torch.stack([top[:,:,0],top[:,:,1]],-1).cpu().numpy().astype('f2'))
        peak,ij=score.max(1)
        row=torch.arange(B,device=device)
        best=top[row,ij]
        margin=peak-score.masked_fill_((axis[ij,None]-axis[None,:]).abs()<.625,-1.).amax(1)
        j0=ij.clamp(1,H-2)
        low,med,high=score[row,j0-1],score[row,j0],score[row,j0+1]
        sub=.5*(high-low)/(2*med-low-high).clamp_min(.001)
        dz=axis[ij]+step*sub.clamp(-.5,.5)
        z=anchors[ix,2]+dz
        support=(corr[row,ij]>CFG['minimum_ncc']).sum(-1)
        ab=idx[row,ij,0];ia=ids[row,a[ab]];ib=ids[row,b[ab]]
        results.append(torch.stack([z,dz,peak,margin,support,best[:,0],best[:,1],best[:,2],angles[ix][row,ab],ia,ib],1).cpu().numpy())
    tab=np.concatenate(results);assert np.isfinite(tab).all()
    np.savez_compressed(out/'gap_sweep.npz',curve=np.concatenate(curves),axis=dh,loc=A['loc'],names=A['names'],**dict(zip('z offset score margin n first second third angle i j'.split(),tab.T)))
    print(site,len(tab),np.percentile(tab[:,2],[25,50,90]),'max_memory_MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    for s in sys.argv[1:] or sites:examine(s)
