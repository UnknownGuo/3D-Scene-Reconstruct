"""Offline-only browser and link tests for the reading page, isolated from personal profiles."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from urllib.parse import urlparse,unquote
import os,json,sys
root=Path(__file__).resolve().parent
folder=root/'reading';dest=root/'reader_checks'
dest.mkdir(exist_ok=True)
assert not (folder/'index.html').is_symlink()
def page_tests(browser,w,h,idx):
    errors=[];remote=[]
    ctx=browser.new_context(viewport=dict(width=w,height=h),locale='zh-CN',offline=True)
    page=ctx.new_page()
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('request',lambda r:remote.append(r.url) if r.url.startswith(('http:','https:')) else None)
    page.goto((folder/'index.html').as_uri(),wait_until='load',timeout=25000)
    assert not errors,errors
    def images():
        page.wait_for_function('[...document.images].every(img=>img.complete)',timeout=12000)
        failures=page.evaluate('[...document.images].filter(x=>x.naturalWidth==0).map(x=>x.src)')
        assert not failures,failures
    images()
    page.screenshot(path=str(dest/('fold-'+str(w)+'.png')))
    count=page.locator('button[data-site]').count()
    if sys.argv[-1]=='final':assert count==3,count
    assert count>=1
    observed=[]
    for j in range(count):
        page.locator('button[data-site]').nth(j).click()
        images()
        label=page.locator('#model h2').inner_text()
        assert page.locator('button[data-site]').nth(j).inner_text() in label
        assert page.locator('.on[data-site]').count()==1
        tabs=page.locator('button[data-layer]')
        seen=set();assert tabs.count()>=6
        for i in range(tabs.count()):
            tabs.nth(i).click();images()
            src=page.locator('#mainpic img').get_attribute('src')
            assert src and src not in seen,src
            seen.add(src)
        tabs.first.click();images()
        for t in page.locator('details>summary').all():
            if not t.evaluate("el=>el.parentElement.open"):t.click()
        inputs=page.locator('.compare input')
        if inputs.count():
            for c in range(inputs.count()):
                slider=inputs.nth(c);slider.focus()
                for key,n in [('End','100%'),('Home','0%')]:
                    slider.press(key)
                    v=page.locator('.compare').nth(c).evaluate('el=>el.style.getPropertyValue("--fraction")')
                    assert v==n,(v,n)
                slider.press('End')
            page.locator('#detail').scroll_into_view_if_needed();images()
            detail=page.locator('#detail .compare')
            if sys.argv[-1]=='final':assert detail.count()>=1
            if detail.count():detail.first.screenshot(path=str(dest/('compare-%s-%s.png'%(j,w))))
            if page.locator('#broad').count():
                assert page.locator('#broad table tbody tr').count()>=6
                page.locator('#broad .compare').first.screenshot(path=str(dest/('broad-%s-%s.png'%(j,w))))
        steps=page.locator('#steps button[data-step]')
        if sys.argv[-1]=='final':assert steps.count()>0
        if steps.count()>0:
            assert page.locator('#prevStep').is_disabled()
            for i in range(steps.count()):
                steps.nth(i).click();images()
                assert page.locator('#traceBody .picked').count()==1
                assert page.locator('#traceBody img').count()>=1
                assert page.locator('#steps button.on').count()==1
            assert page.locator('#nextStep').is_disabled()
            if steps.count()>1:
                page.locator('#prevStep').click();images()
                assert page.locator('#steps button.on').get_attribute('data-step')==str(steps.count()-2)
                page.locator('#nextStep').click();images()
            page.locator('#traceBody').screenshot(path=str(dest/('agent-%s-%s.png'%(j,w))))
        grids=page.locator('button[data-probe]')
        if sys.argv[-1]=='final':assert grids.count()>0
        pages=set()
        for i in range(grids.count()):
            grids.nth(i).click();images()
            im=page.locator('#checkGrid img').get_attribute('src')
            assert im and im not in pages
            pages.add(im)
            markers=page.locator('#checkGrid figcaption a').get_attribute('href')
            assert (folder/unquote(markers)).is_file()
            assert page.locator('button.on[data-probe]').count()==1
        assert page.locator('img[alt="全 A 区第三版参考图"]').count()==1
        files=page.locator('a[href]').evaluate_all('a=>a.map(x=>x.getAttribute("href"))')
        for f in files:
            if f.startswith('https://') or f.startswith('#') or f=='../../00_三维重建报告.html':continue
            p=(folder/unquote(f)).resolve()
            assert p.is_relative_to(folder) and p.is_file() and p.stat().st_size>100,(f,p)
        flow=page.evaluate('document.documentElement.scrollWidth - window.innerWidth')
        assert flow<=1,(label,w,flow)
        observed.append(dict(label=label,views=len(seen),links=len(files),sliders=inputs.count()))
    assert not errors,errors
    assert not remote,remote
    ctx.close()
    return dict(width=w,height=h,scenario=observed)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True)
    try:result=[page_tests(browser,w,h,i) for i,(w,h) in enumerate([(1440,960),(390,844)])]
    finally:browser.close()
    (dest/'tested.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
    print('browser:',result)
