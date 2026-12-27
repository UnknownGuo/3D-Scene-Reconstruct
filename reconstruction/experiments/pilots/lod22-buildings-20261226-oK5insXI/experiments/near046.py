from registered import *
from rhythm import local
from bays import addtrend
c=load('objects/B046/case.json');R=load('objects/B046/fit.json');a=Cameras();rows=a.rows(c)
from PIL import ImageDraw
a.need_rgb=True
g=Image.new('RGB',(1180,4*212),'#111');dr=ImageDraw.Draw(g)
for i,r in enumerate(rows[:12]):
 cam,im=a.read(r);im=Image.fromarray(im[:,:,::-1]);im.thumbnail((390,186))
 x,y=392*(i%3),212*(i//3);g.paste(im,(x,y));dr.text((x+5,y+186),r['id'])
g.save(ROOT/'checks'/'hall46views.jpg',quality=90)
