"""Small roof contact print to inspect omissions, no feedback to the estimator."""
import sys,os,json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name
font=ImageFont.truetype('DejaVuSans.ttf',13)
def l(p):return json.loads(p.read_text())
keys=[]
for row in l(W/'manifest.json')['rows']:
    q=B/row['key']
    if not (q/'delivery.json').exists():continue
    if l(q/'metrics.json')['kept']==0:keys.append(row['key'])
for start in range(0,len(keys),24):
    sheet=Image.new('RGB',(1200,6*182),(249,249,244));d=ImageDraw.Draw(sheet)
    for j,k in enumerate(keys[start:start+24]):
        im=Image.open(B/k/'roof.png').convert('RGB');im.thumbnail((295,154))
        x,y=j%4*300,j//4*182
        sheet.paste(im,(x+(300-im.width)//2,y+22+(154-im.height)//2))
        d.text((x+5,y+2),k,font=font,fill=(14,48,65))
    sheet.save(W/('omission%d.jpg'%(start//24)),quality=90)
print('count',len(keys))
