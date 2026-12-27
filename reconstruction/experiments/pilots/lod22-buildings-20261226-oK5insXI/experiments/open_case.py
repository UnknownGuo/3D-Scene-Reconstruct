from registered import *
from PIL import ImageDraw
target=sys.argv[1];c=load('objects/'+target+'/case.json');a=Cameras();rows=a.rows(c);a.need_rgb=True
images=[]
for r in rows:
 cam,im=a.read(r);im=Image.fromarray(im[:,:,::-1]);images.append((im.width*im.height,r['id'],im))
b=Image.new('RGB',(1240,4*380),'#282f35');d=ImageDraw.Draw(b)
for i,(_,name,im)in enumerate(sorted(images,reverse=True)[:8]):
 im.thumbnail((610,350));x,y=(i%2)*620,(i//2)*380;b.paste(im,(x,y));d.text((x+4,y+357),name)
b.save(ROOT/'checks'/(c['site']+target+'views.jpg'),quality=92)
