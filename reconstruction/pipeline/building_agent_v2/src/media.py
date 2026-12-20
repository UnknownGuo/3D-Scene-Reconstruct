"""Cloud viewing copies. Originals stay available inside the job for guest code."""
from pathlib import Path
from PIL import Image
import hashlib,io,os,json,sys
def preview(p,root):
    src=(root/p).resolve()
    assert src.is_relative_to(root.resolve()) and src.suffix in ('.jpg','.png')
    data=src.read_bytes(); ident=hashlib.sha256(data).hexdigest()
    d=root/'previews';d.mkdir(exist_ok=True)
    dest=d/(ident+'.jpg')
    with Image.open(src) as im:
        if im.mode in ('I','I;16') or (max(im.size)<=2000 and len(data)<220000):
            return p
        if not dest.exists():
            im.thumbnail((2000,2000),Image.Resampling.LANCZOS)
            if 'A' in im.getbands():
                bg=Image.new('RGB',im.size,(64,69,73))
                bg.paste(im,mask=im.getchannel('A'));im=bg
            buf=io.BytesIO();im.convert('RGB').save(buf,'JPEG',quality=80,optimize=True)
            assert buf.tell()<=4718592
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(buf.getvalue());os.replace(tmp,dest)
    return str(dest.relative_to(root))
def cut(p,box):
    if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise ValueError('rect is [x0,y0,x1,y1] in requested image pixels')
    x,y,r,b=box
    with Image.open(p) as im:
        if not (0<=x<r<=im.width and 0<=y<b<=im.height):raise ValueError('rect out of bounds')
        dest=p.with_name(p.name+'.'+'-'.join(map(str,box))+'.png')
        if not dest.exists():im.crop(box).save(dest)
    return dest
if __name__=='__main__':
    root=Path.cwd()
    print(json.dumps([preview(p,root) for p in json.load(sys.stdin)]))
