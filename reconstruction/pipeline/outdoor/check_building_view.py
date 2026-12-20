"""Local-only validation of native mesh, switching, rotation, zoom, phone and software fallback."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from urllib.parse import unquote
import sys,json
root=Path(__file__).resolve().parent
dest=root/'reader_checks'
files=sorted((root/'reading').glob('*/建筑检查.html')) if sys.argv[-1]=='final' else [dest/'tool-example.html']
assert len(files)==(3 if sys.argv[-1]=='final' else 1)
def verify(b,path,j,w,h,fallback=False):
    ctx=b.new_context(offline=True,viewport=dict(width=w,height=h))
    errors=[];loads=[];page=ctx.new_page()
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:loads.append(r.url) if r.url.startswith(('https:','http:')) else None)
    page.on('console',lambda m:errors.append(m.text[:120]) if m.type=='error' else None)
    if fallback:page.add_init_script('HTMLCanvasElement.prototype.getContext=function(type){return null}')
    page.goto(path.as_uri(),wait_until='load')
    page.wait_for_function('document.querySelector("canvas").dataset.state || document.querySelector("canvas").hidden',timeout=25000)
    assert not errors and not loads,(errors,loads)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    if sys.argv[-1]=='final':
        for link in page.locator('a').all():
            assert (path.parent/unquote(link.get_attribute('href').split('#')[0])).is_file()
    if fallback:
        page.wait_for_function('document.querySelector("#fallback").naturalWidth>100')
        assert page.locator('canvas').is_hidden()
        ctx.close();return dict(fallback=True)
    canvas=page.locator('canvas');assert canvas.is_visible(),'WebGL not ready'
    def state():return canvas.get_attribute('data-state')
    def sample():
        return page.evaluate('''()=>{const cv=document.querySelector('canvas'),g=cv.getContext('webgl');
            const W=cv.width,H=cv.height,a=new Uint8Array(W*H*4);
            g.readPixels(0,0,W,H,g.RGBA,g.UNSIGNED_BYTE,a);
            if(g.getError()!==0)throw Error("WebGL error");
            let n=0,hash=0;for(let i=0;i<a.length;i+=68){
             if(Math.abs(a[i]-a[0])+Math.abs(a[i+1]-a[1])+Math.abs(a[i+2]-a[2])>12)n++;
             hash=(((hash<<5)-hash)+a[i]*128+a[i+1]*8+a[i+2])|0}
            return [hash,n*17/(W*H)]}''')
    page.screenshot(path=str(dest/('detail-%s-%s.png'%(j,w))))
    modes=[]
    for i in [0,1,2,3]:
        t=page.locator('[data-mode="%d"]'%i)
        if t.is_disabled():continue
        t.click()
        assert state().startswith(str(i)+',') and t.get_attribute('aria-pressed')=='true'
        n,d=sample()
        assert .003<d<.87,(i,n,d)
        modes.append(n)
    assert len(set(modes))==len(modes)
    if len(modes)>2:assert page.locator('.legend').is_visible()
    page.locator('#wire').click()
    assert state().split(',')[1]=='1'
    page.locator('#top').click()
    assert state().split(',')[2:4]==['0','90']
    start=state();canvas.press('ArrowRight');assert state()!=start
    page.locator('#reset').click()
    begin=state();a=sample()
    box=canvas.bounding_box();x=box['x']+box['width']/2;y=box['y']+box['height']/2
    page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+111,y+39,steps=5);page.mouse.up()
    assert begin!=state() and sample()[0]!=a[0]
    page.locator('#plus').click();assert float(state().split(',')[-1])>1
    page.locator('#minus').click();page.locator('#reset').click()
    assert begin==state() and sample()[0]==a[0]
    assert not errors and not loads,(errors,loads)
    ctx.close()
    return dict(site=j,width=w,modes=len(modes),drawing=a,rotation=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    test=[]
    try:
        for j,path in enumerate(files):
            for w,h in [(1440,960),(390,844)]:
                result=verify(browser,path,j,w,h)
                print(path.name,result,flush=True);test.append(result)
        test.append(verify(browser,files[0],0,390,844,True))
    finally:browser.close()
    (dest/'webgl-test.json').write_text(json.dumps(test,indent=1))
