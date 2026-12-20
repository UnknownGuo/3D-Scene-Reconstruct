from common import *
from PIL import Image,ImageDraw, ImageFont
def sheet(s):
 r=work(s);a=load(r/'split.json');d,mp=mapping(s,r)
 z=Image.new('RGB',(6*240,5*162))
 for i,n in enumerate(a['dev']+a['extra']):
  img=Image.open(d/'images'/n).convert('RGB').resize((240,159))
  draw=ImageDraw.Draw(img);draw.text((2,1),str(i),fill='white',stroke_width=2,stroke_fill='black',font=ImageFont.load_default(size=16))
  z.paste(img,(240*(i%6),162*(i//6)))
 z.save(r/'dev.jpg',quality=89)
for s in SITES:sheet(s)
