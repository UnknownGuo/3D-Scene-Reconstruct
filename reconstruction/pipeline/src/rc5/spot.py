from common import *
from PIL import Image,ImageDraw,ImageFont
def make(s):
 root=work(s);sp=load(root/'split.json');d,mp=mapping(s,root)
 images=sp['dev']+sp['extra'];all=[]
 for n in images:
  trial=load(root/'trials'/(Path(n).stem+'.json'))
  for k,q in enumerate(trial['arms']['ext0.3']):
   if q['cid'] in (1,6,3):
    all.append(dict(n=n,k=k,box=q['box'],score=q['score'],cid=q['cid']))
 rows=[];canvas=Image.new('RGB',(7*152,4*126))
 for j,group in enumerate([(1,.3,.45),(1,.45,1.01),(6,.4,1.01),(3,.4,1.01)]):
  candidates=[q for q in all if q['cid']==group[0] and group[1]<=q['score']<group[2]]
  for col,h in enumerate(np.linspace(0,len(candidates)-1,min(7,len(candidates)),dtype=int)):
   q=candidates[h];img=Image.open(d/'images'/q['n']).convert('RGB');a,b,c,e=q['box']
   size=min(1580,max(110,max(c-a,(e-b)*1.2)*1.55));x=max(0,min((a+c-size)/2,img.width-size));y=max(0,min((b+e-size*.83)/2,img.height-size*.83))
   image=img.crop((x,y,x+size,y+size*.83)).resize((152,126))
   draw=ImageDraw.Draw(image);draw.rectangle(((a-x)/size*152,(b-y)/size*152,(c-x)/size*152,(e-y)/size*152),outline='yellow')
   q['number']=j*7+col;rows.append(q);draw.text((2,0),str(q['number']),fill='white',stroke_width=2,stroke_fill='black',font=ImageFont.load_default(size=14))
   canvas.paste(image,(col*152,j*126))
 canvas.save(root/'spot.jpg',quality=93);save(root/'spot.json',rows)
if __name__=='__main__':
 for s in sys.argv[1:] or SITES:make(s)
