from pathlib import Path
from PIL import Image,ImageFont,ImageDraw,ImageOps
import sys
P=Path(sys.argv[1]);Q=Path(sys.argv[2]);Q.mkdir(exist_ok=True,parents=True)
def font(n,idx=0):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n,index=idx)
def draw(key,lab,sub,notes,out):
 im=Image.new('RGB',(1400,2880),'#F4F3EB');d=ImageDraw.Draw(im);fg='#152F33';g='#0B705A';d.rectangle((0,0,1399,175),fill=fg);d.text((59,26),'LoD 2.2 – 2.3    /    第三轮实物对照     ·     '+lab,fill='#B1DFCC',font=font(30));d.text((59,77),sub,fill='white',font=font(49,1));
 for j,(src,tag,note) in enumerate(zip(['photo','before','after'],['原片','D5','R3'],notes)):
  y=200+j*880;image=Image.open(P/'views'/src/(key+'.png')).convert('RGB');assert image.size==(1280,800);im.paste(image,(60,y+56));d.rounded_rectangle((60,y,184,y+43),radius=11,fill=(fg,g,g)[j]);d.text((122,y+21),tag,anchor='mm',fill='white',font=font(27,1));d.text((211,y+23),note,anchor='lm',fill=fg,font=font(28))
 d.text((60,2840),'相同建模机位  ·  1280 × 800 原尺寸裁图  /  材质与树形为代理，非独立验收真值',font=font(23),fill='#505F59');im.save(Q/out,optimize=True)
draw('crown_village_farm','村庄','村庄 T041：从规则多面体换成树冠模具',['建模集 0460 号照片，树冠连片，单株边界不明确。','旧冠外轮廓较规整，能看出多边形边。','模具替换后形状和颜色都变了；不代表识别出了树种。'],'树冠_同机位.png')
draw('shore','水库','岸内仍有台阶，色差降低不代表轮廓连续',['建模集 reservoir_0068.JPG，反光与植被在岸边交错。','硬折角沿岸带边缘排列。','原缝峰值色差 P90：39 → 37。右岸仍可见锯齿和三角面。'],'岸带_同机位.png')
