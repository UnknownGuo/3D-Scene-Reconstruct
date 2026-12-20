"""Bundle only private local reading assets. Never publish these frames."""
from core import *
from PIL import ImageDraw,ImageFont
root=P/'releases/v5-01/reader'
def make(s):
 out=folder(s);dest=root/'media'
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
   ring=a['checks'][t['id']]['ring']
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
 t=load(out/'test.json');ev=load(out/'evidence.json');k=load(out/'vehicle_audit.json')
 counts=[sum(b.get(typ+'_'+label,0) for label in ['main','review']) for typ in ['building','tree','vehicle']]
 q.pop('contact');q['ready']=[b.get(typ+'_main',0) for typ in ['building','tree','vehicle']]
 return dict(s=s,c=c['summary'],frames=c['frames'],q=q,n=counts,j=t,win=a['viewport'],g=a['ground'],extra=a['extra'],u=[ui[str(i)]['visible'] for i in range(3)],primary=len([m for m in a['primary'] if m]),total=len(a['primary']),uncap=[ev['anchors_min3_cap'],ev['anchors_min3_full']],ev=len(ev['frames']),cars=[k['counts'].get('annotated',0),k['counts'].get('in_roi',0),k['proposals'],k['objects']])
if __name__=='__main__':
 from shutil import copyfile
 copyfile(P/'releases/v5-01/before_shore/media/reservoir-model.webp',root/'media/reservoir-before.webp')
 Image.open(folder('reservoir')/'hole.jpg').save(root/'media/reservoir-hole.webp',quality=94)
 data=[make(s) for s in sys.argv[1:] or sites]
 print([(r['s'],r['n'],r['ev'],r['cars']) for r in data])
 if len(data)==3:
  assert sum(len(m['frames']) for m in data)==23
  assert sum(m['ev'] for m in data)==360
  html=(P/'src/v5/reader.html').read_text().replace('__SITES__',json.dumps(data,ensure_ascii=False))
  (root/'index.html').write_text(html)
