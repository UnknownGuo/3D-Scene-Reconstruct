"""Bundle only private local reading assets. Never publish these frames."""
from core import *
from PIL import ImageDraw,ImageFont
root=P/'releases/v5-01p/reader'
def make(s):
 out=base(s)/"v5-01p";dest=root/'media'
 q=load(out/'qa.json');assert not q['errors'] and q['sha']==sha(out/'V5.blend')
 ui=load(out/'V5.ui.json');c=load(out/'compare.json');a=load(out/'audit.json');b=q['summary']
 for i in range(3):
  im=Image.open(out/f'V5{i}.png')
  im.save(dest/f'{s}-ui{i}.webp',quality=94)
 grid=np.load(out/'grid.npz');rgb=grid['rgb'][::-1];H,W=rgb.shape[:2];scale=3
 v=Image.fromarray(clip8(rgb)).resize((W*scale,H*scale),Image.Resampling.BICUBIC)
 draw=ImageDraw.Draw(v,'RGBA')
 land=np.load(out/'land.npz');wet=land['w'][::-1];pp=np.zeros((H,W,4),'u1')
 pp[wet==2]=[35,156,255,160];pp[wet==4]=[247,79,166,125]
 v.paste(Image.fromarray(pp).resize(v.size,Image.Resampling.NEAREST),(0,0),Image.fromarray(pp[:,:,3]).resize(v.size,Image.Resampling.NEAREST))
 inv=load(out/'inventory.json')
 for t in inv:
  k=t['cls']
  if k=='building':
   xy=np.array(sh.from_geojson(t['polygon']).exterior.coords)
   xy[:,1]=H*.5-xy[:,1];draw.line(list(map(tuple,xy*2*scale)),fill='#b37dfb' if t['status']=='candidate' else '#ff7154',width=3)
  elif k=='vehicle' and t['status']!='candidate':
   x,y=t['center'];pt=x*2*scale,(H-2*y)*scale
   draw.ellipse((pt[0]-4,pt[1]-4,pt[0]+4,pt[1]+4),fill='#f9dc54',outline='#151515',width=1)
   ring=a['direct']['per_vehicle'][t['id']]
   if ring is not None and abs(ring)>.2:
    draw.ellipse((pt[0]-9,pt[1]-9,pt[0]+9,pt[1]+9),outline='#ff4333',width=3)
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15)
 for key,prefix,col in [('primary','B','#ffffff'),('road','R','#8affe4'),('pond_area','P','#88dcff'),('water_review','P','#88dcff')]:
  for i,r in enumerate(a['landmarks'][key]):
   x,y=[(z+.5)*scale for z in r['uv']];draw.ellipse((x-6,y-6,x+6,y+6),outline='#121620',width=4)
   draw.ellipse((x-5,y-5,x+5,y+5),outline=col,width=2)
   draw.text((x+7,y-20),prefix+str(i+1),font=font,fill=col,stroke_width=2,stroke_fill='#111111')
 if a['extra']['crest']:
  low,high=load(P/'configs/v5/review.json')[s]['crest_line_from_south']
  for y in [low,high]:draw.line([(1,(H-y*2)*scale),((W-1)*scale,(H-y*2)*scale)],fill='#8affe4',width=2)
 v.save(dest/f'{s}-sample.webp',quality=95)
 shape=load(out/'roof_check.json');cl=load(out/'class_changes.json')
 old=load(folder(s)/'qa.json')
 Image.open(folder(s)/'V50.png').save(dest/f'{s}-prior.webp',quality=94)
 cnt=lambda rows:[sum(rows.get(k+'_'+t,0) for t in ('main','review')) for k in ['building','tree','vehicle']]
 if load(out/'domain.json')['e_sha']!=load(folder(s)/'domain.json')['e_sha']:raise ValueError(s)
 assert sha(out/'V5.blend')==q['sha']
 return dict(id=s,counts=cnt(b),old=cnt(old['summary']),nview=len(load(out/'domain.json')['views']),m=c['summary'],frames=c['frames'],viewport=a['viewport'],
             visible=[ui[str(j)]['visible'] for j in range(3)],mb=round(q['size']/1e6,2),unresolved=cl['unresolved'],ridge=shape['ridges'],sha=q['sha'],clip=a['extra']['clipped'],ready=b.get('building_main',0))
if __name__=='__main__':
 data=[make(s) for s in sites]
 assert sum(r['nview'] for r in data)==360 and sum(len(r['frames']) for r in data)==23
 media=root/'media'
 Image.open(base(sites[1])/'v5-01p/landmarks.webp').crop((0,12*196,1144,13*196)).save(media/'R3.webp',quality=94)
 for s,k,j,n in [(sites[0],'V076',0,'false'),(sites[1],'V007',0,'car')]:
  f=base(s)/'v5-01p/cars'/(k+'_'+str(j)+'.png');Image.open(f).save(media/(n+'.webp'),quality=94)
 html=(P/'src/v5p/reader.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False))
 assert '__DATA__' not in html
 (root/'index.html').write_text(html)
 print([(r['id'],r['counts'],r['nview'],r['ridge'],r['clip']) for r in data])
