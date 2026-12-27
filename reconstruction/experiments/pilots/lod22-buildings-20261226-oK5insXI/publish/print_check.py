from pathlib import Path
from playwright.sync_api import sync_playwright
import sys,subprocess,json
cd=Path.cwd();docs=cd/'docs';out=cd/'checks/reader';out.mkdir(exist_ok=True,parents=True)
tmp=cd/'tmp/pdfs';tmp.mkdir(parents=True,exist_ok=True)
with sync_playwright()as w:
    b=w.chromium.launch()
    p=b.new_page(viewport={'width':1100,'height':1280},device_scale_factor=1.55)
    p.route('**/*',lambda r:r.continue_() if r.request.url.startswith(('file:','data:'))else r.abort())
    p.emulate_media(media='print')
    def read(name):
        p.goto((docs/name).as_uri())
        p.evaluate('document.fonts.ready')
        p.evaluate('Promise.all(Array.from(document.images).map(v=>v.decode()))')
    read('pair.html')
    p.locator('#b045-compare').screenshot(path=docs/'B045-compare.png')
    read('print.html')
    q=p.evaluate("""Array.from(document.querySelectorAll('.sheet')).map(page=>{
       const body=page.querySelector('.body'),r=body.getBoundingClientRect(),f=page.querySelector('.pagefoot').getBoundingClientRect()
       return {gap:Math.round(f.top-r.bottom),width:Math.round(r.width),excess:Math.max(...Array.from(page.querySelectorAll('td,th,img,div')).map(x=>Math.round(x.getBoundingClientRect().right-r.right)))}
    })""")
    print('LAYOUT',q,flush=True)
    dest=docs/'建筑精修简报.pdf'
    p.pdf(path=dest,prefer_css_page_size=True,print_background=True,display_header_footer=False,tagged=True,outline=True)
    b.close()
text=subprocess.check_output(['pdftotext','-layout',str(dest),'-']).decode()
pages=[a.strip()for a in text.split(chr(12)) if a.strip()]
print('PAGES',len(pages),'SIZE',dest.stat().st_size,flush=True)
assert len(pages)==len(q)==6
for i,t in enumerate(pages,1):
    assert '内部开发复核'in t and '0%d / 06'%i in t,(i,t[-120:])
assert all(n in text for n in ['B045','B001','B002','B035','B095','B048','16.13','Sionna'])
subprocess.run(['pdftoppm','-scale-to','1080','-png',str(dest),str(tmp/'brief')],check=True)
(out/'print_check.json').write_text(json.dumps(dict(pages=len(pages),layout=q),indent=2))
if '--draft'not in sys.argv:
    assert all(v['gap']>=10 and v['excess']<2 for v in q)
    for name in ('pair.html','print.html'):(docs/name).replace(out/name)
