from pathlib import Path
from playwright.sync_api import sync_playwright
import os
base=Path(os.environ['A'])
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True)
    for w,h in [(1420,1060),(390,860)]:
        p=browser.new_page(viewport={"width":w,"height":h})
        errors=[];p.on("pageerror",lambda err:errors.append(str(err)))
        p.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
        p.goto((base/'report/index.html').as_uri())
        p.wait_for_selector('#subject:not(:empty)',timeout=3000)
        p.wait_for_function('document.querySelector("#model").naturalWidth>0')
        assert p.locator('#rows tr').count()==9
        assert p.evaluate('document.documentElement.scrollWidth')<=w
        p.screenshot(path=base/'logs'/('screen%d.png'%w))
        seen=0
        for btn in p.locator('#tabs button').all():
            btn.click()
            bid=btn.inner_text()
            assert bid in p.locator('#subject').inner_text()
            for which,img in [('left','evidence'),('right','model')]:
                for b in p.locator('#'+which+' button').all():
                    k=b.get_attribute('data-view')
                    b.click()
                    p.wait_for_function('([im,key])=>{const i=document.getElementById(im);return i.src.includes(key)&&i.complete&&i.naturalWidth>0}',arg=[img,bid+'/'+k],timeout=3000)
                    seen+=1
            p.locator('#ledger summary').click()
            assert p.locator('#parts tr').count()>=1
            assert p.evaluate('document.documentElement.scrollWidth')<=w
            p.locator('#ledger summary').click()
        p.locator('#rows button').first.click()
        assert 'B049' in p.locator('#subject').inner_text()
        p.locator('.stage').last.click();assert p.locator('dialog').is_visible()
        p.keyboard.press('Escape');assert not p.locator('dialog').is_visible()
        p.goto((base/'report/index.html').as_uri()+'#B061')
        p.wait_for_function('document.querySelector("#subject").textContent.includes("B061")')
        assert not errors,errors
        print(w,'verified',seen,'image switches, ledger, dialogue, navigation, no network',flush=True)
        p.close()
    browser.close()
