from sources import *
from PIL import Image,ImageDraw
dl=np.load(A/'work/A/base.npz')
gc=np.load(A/'work/A/ground.npz')
rgb=np.load(A.parent.parent/'work/A/cloud.npz')['rgb']
M=load(QA/'a_full.json')['artificial_paving']
canvas=Image.new('RGB',(1040,530))
for i,x in enumerate(M):
    cx,cy=((np.mean(x['bounds_xy'],0)+[423,497])*2).astype('i')
    ys,xs=np.s_[cy-60:cy+60,cx-60:cx+60]
    local=rgb[ys,xs];a=dl['label'][ys,xs];b=gc['cat'][ys,xs]
    tinted=local.copy()
    tinted[a==6]=[255,100,100]
    tinted[b==6]=[50,80,255]
    for j,t in enumerate([local,tinted]):
        p=Image.fromarray(t[::-1]).resize((252,252),resample=Image.Resampling.NEAREST)
        canvas.paste(p,(3+260*i,3+260*j))
canvas.save(QA/'materials_a.png')
