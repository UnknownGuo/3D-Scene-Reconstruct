"""Test the actual offline scene files with software WebGL. Run on Linux, never require network."""
from playwright.sync_api import sync_playwright,expect
import re
from pathlib import Path
from urllib.parse import unquote
import sys,json
root=Path(__file__).resolve().parent
dest=root/'reader_checks'
full=sys.argv[-1]=='final'
coarse=len(sys.argv)==4 and sys.argv[1]=='--coarse'
if coarse:
    folder=root/'reading_coarse'/sys.argv[2]
    assert folder.resolve().parent==root/'reading_coarse'
    dest=dest/('webgl-'+sys.argv[2])
    dest.mkdir(exist_ok=True)
    files=sorted(folder.glob('*/粗模浏览.html'))
    assert len(files)==int(sys.argv[3]) and files
else:
    files=sorted((root/'reading').glob('*/场景检查.html')) if full else [dest/(sys.argv[1] if len(sys.argv)>2 else 'scene-example.html')]
    assert len(files)==(3 if full else 1)
def verify(browser,path,j,w,h,fallback=False):
    c=browser.new_context(offline=True,viewport=dict(width=w,height=h))
    errors=[];loads=[];page=c.new_page()
    page.set_default_timeout(60000)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:loads.append(r.url) if r.url.startswith(('https:','http:')) else None)
    page.on('console',lambda m:errors.append(m.text[:200]) if m.type=='error' else None)
    if fallback:page.add_init_script('HTMLCanvasElement.prototype.getContext=function(type){return null}')
    page.goto(path.as_uri(),wait_until='load',timeout=90000)
    # Keep the offline CSP. WebGL can finish asynchronously after the initial navigation.
    expect(page.locator('canvas')).to_have_attribute('data-state',re.compile('.+'),timeout=60000)
    state=lambda:page.get_attribute('canvas','data-state')
    assert not errors and not loads,(errors,loads)
    if fallback:
        assert state()=='fixed'
        page.locator('#still').evaluate('async img => { await img.decode() }')
        assert page.locator('#still').evaluate('img => img.naturalWidth>0')
        c.close();return dict(fallback=True)
    assert state()!='fixed'
    assert page.get_attribute('canvas','data-verified')=='1'
    def checkwidth():
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    def changed(cb):
        old=state();cb()
        expect(page.locator('canvas')).not_to_have_attribute('data-state',old,timeout=60000)
        assert state() and state()!=old
        assert not errors,(errors,loads)
    checkwidth()
    key=lambda s:page.locator('canvas').press(s)
    def click(s):changed(lambda:page.click(s))
    def snap(tag):
        page.screenshot(path=str(dest/('scene-%s-%s-%s.png'%(j,w,tag))),full_page=True)
    sel=lambda:page.evaluate("Number(document.querySelector('canvas').dataset.state.split(',')[5])")
    data=page.evaluate('({meshes:SC.items.length,full:SC.full,engineer:SC.engineer,focus:SC.focus,faces:SC.faces})')
    assert data['meshes']==data['full']
    snap('home')
    # Equal metre length along viewport axes and no cropping of the actual initial view.
    assert page.evaluate("""()=>{let gl=canvas.getContext('webgl2'),pr=gl.getParameter(gl.CURRENT_PROGRAM);
        const a=gl.getUniform(pr,gl.getUniformLocation(pr,'scale'));
        if(Math.abs(a[0]*canvas.clientWidth-a[1]*canvas.clientHeight)>1e-5)return false;
        let px=new Uint8Array(4*canvas.width);
        for(let row of [0,1,canvas.height-2,canvas.height-1]){
          gl.readPixels(0,row,canvas.width,1,gl.RGBA,gl.UNSIGNED_BYTE,px);
          for(let i=0;i<px.length;i+=4)if(px[i]<230||px[i+1]<230||px[i+2]<230)return false;
        }
        return true;
    }""")
    assert page.evaluate("""()=>{
       let gl=document.querySelector('canvas').getContext('webgl2'),p=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);
       gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,p);
       let n=0;for(let i=0;i<p.length;i+=4)if(p[i]<210||p[i+1]<210||p[i+2]<210)n++;
       return n>p.length/4*.02 && gl.getError()===gl.NO_ERROR;
    }""")
    click('[data-mode="1"]')
    assert str(data['engineer'])==page.inner_text('#count').split(' / ')[0].replace(',','')
    click('[data-mode="2"]')
    assert '浏览补面或临时水面' in page.inner_text('#palette')
    click('[data-mode="0"]')
    click('#over');changed(lambda:key('ArrowDown'));changed(lambda:key('+'))
    click('#objects input[value="0"]');checkwidth()
    click('#home')
    if coarse:
        assert data['focus']==0 and not page.locator('#detail').is_visible()
        assert '精修' not in page.inner_text('body')
        first=page.locator('#choose option').nth(1)
        if first.count():
            option=first.get_attribute('value')
            changed(lambda:page.select_option('#choose',option))
            assert sel()==int(option)
            assert page.evaluate('document.querySelector("#desc").textContent.includes(SC.items[Number(document.querySelector("#choose").value)-1].id)')
            checkwidth()
            changed(lambda:key('Escape'));assert sel()==0
    if data['focus']:
        click('#go');checkwidth()
        assert sel()==data['focus']
        snap('focus')
        changed(lambda:key('Escape'));assert sel()==0
        # Ortho overhead centre may be outside the footprint of a concave roof. Verify picking
        # on a known visible surface in the central area rather than relying on the box centre.
        click('#over')
        canvas=page.locator('canvas');canvas.scroll_into_view_if_needed()
        samples=page.evaluate("""()=>{let cv=document.querySelector('canvas'),gl=cv.getContext('webgl2'),p=new Uint8Array(cv.width*cv.height*4),r=cv.getBoundingClientRect();
          gl.readPixels(0,0,cv.width,cv.height,gl.RGBA,gl.UNSIGNED_BYTE,p);let arr=[];
          for(let y=10;y<cv.height-10;y+=5)for(let x=10;x<cv.width-10;x+=5){
           let idx=4*(y*cv.width+x);if(p[idx]<110||p[idx+1]>p[idx]*.55||p[idx+2]>p[idx]*.55)continue;
           arr.push([(x+.5)*r.width/cv.width,(cv.height-y-.5)*r.height/cv.height,(x-cv.width/2)**2+(y-cv.height/2)**2])
          }return arr.sort((a,b)=>a[2]-b[2]).slice(0,12) }""")
        assert samples,'no visible roof'
        for x,y,_ in samples:
            canvas.click(position=dict(x=x,y=y))
            if sel()==data['focus']:break
        assert sel()==data['focus'],(sel(),data,samples[:2])
        assert page.evaluate('document.querySelector("#desc").textContent.includes(SC.items[SC.focus-1].id)')
    for link in page.locator('a:visible').all():
        destfile=link.get_attribute('href')
        if full or coarse:assert (path.parent/unquote(destfile.split('#')[0])).is_file(),destfile
    assert not errors and not loads,(errors,loads)
    checkwidth();c.close()
    return dict(j=j,width=w,**data)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    out=[]
    try:
        for j,path in enumerate(files):
            for w,h in [(1440,920),(390,844)]:
                result=verify(browser,path,j,w,h);print(result,flush=True);out.append(result)
        for i,f in enumerate(files if coarse else files[:1]):out.append(verify(browser,f,i,390,844,True))
    finally:browser.close()
    (dest/'webgl-scene.json').write_text(json.dumps(out,indent=1))
