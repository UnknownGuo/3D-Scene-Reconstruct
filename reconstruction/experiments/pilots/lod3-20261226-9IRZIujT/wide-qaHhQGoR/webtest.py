import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
W=Path(__file__).resolve().parent;R=W/'report';data=json.loads((W/'summary.json').read_text())
ds=[x for x in data if x['done']]
with sync_playwright() as engine:
    browser=engine.chromium.launch(headless=True,args=['--disable-gpu','--disable-dev-shm-usage'])
    for width,height in [(1440,1020),(390,844)]:
        p=browser.new_page(viewport={'width':width,'height':height});errors=[]
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('request',lambda r:errors.append(r.url)if not r.url.startswith('file:') else None)
        p.goto((R/'index.html').as_uri())
        if errors:raise ValueError(errors[:3])
        p.wait_for_function("document.getElementById('photo').naturalWidth>0",timeout=4500)
        assert p.evaluate('document.documentElement.scrollWidth')<=width
        p.evaluate("async()=>{await Promise.all(Array.from(document.images).filter(i=>i.getAttribute('src')).map(i=>i.decode()));await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))) }")
        p.screenshot(path=W/('view%d.png'%width))
        p.locator('#viewer').scroll_into_view_if_needed()
        p.evaluate("async()=>{await Promise.all(Array.from(document.images).filter(i=>i.getAttribute('src')).map(i=>i.decode()));await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))) }")
        p.screenshot(path=W/('viewer%d.png'%width))
        p.locator('.view').last.click();assert p.locator('#zoom').is_visible()
        p.keyboard.press('Escape');assert not p.locator('#zoom').is_visible()
        p.locator('#next').click();p.locator('#prev').click()
        for btn in p.locator('[data-filter]').all():
            btn.click();sel=btn.get_attribute('data-filter')
            assert str(sum(x['site']==sel for x in data))+' 栋' in p.locator('#matches').text_content()
        p.locator('#clear').click()
        p.locator('.forward').first.click();p.locator('.back').first.click()
        p.locator('#query').fill('B010')
        assert 'b_block/B010' in p.locator('#cards').inner_html()
        p.locator('#clear').click();p.locator('#layout').click()
        p.locator('#listbody button:enabled').first.click()
        p.locator('#rating').select_option('empty')
        assert p.locator('#listbody button').count()>0
        p.locator('#clear').click();p.locator('#family').select_option('hvac')
        assert p.locator('#listbody button').count()>0
        p.locator('#clear').click();p.locator('#layout').click()
        p.locator('summary').last.click()
        assert p.evaluate('document.documentElement.scrollWidth')<=width
        p.locator('summary').last.click()
        assert p.locator('#heatRows button').count()==sum(bool(x['kinds'].get('solar_thermal')) for x in ds)
        assert p.evaluate('units.reduce((n,a)=>n+a[3],0)')==sum(x['n'] for x in ds)
        p.locator('#heatRows button').first.click()
        assert p.locator('#heatRows button').first.get_attribute('data-heat') in p.locator('#path').text_content()
        p.locator('#types button[data-family="pv_array"]').first.click()
        assert p.locator('#family').input_value()=='pv_array'
        p.locator('#clear').click()
        p.goto((R/'index.html').as_uri()+'#village_farm/B060')
        p.wait_for_function("document.getElementById('path').innerText.includes('village_farm/B060')")
        p.locator('#left button[data-img="visible_overlay"]').click()
        assert 'visible_overlay' in p.locator('#photo').get_attribute('src')
        tested=p.evaluate("""async () => {
          let nm=0,keys=0;
          for(const x of ds){
            show(x.key,false);
            if(!document.getElementById('path').innerText.includes(x.key))throw Error('wrong key');
            for (const id of ['left','right']){
              const tags=Array.from(document.querySelectorAll('#'+id+' button')).map(b=>b.dataset.img)
              for (const key of tags) {
                document.querySelector('#'+id+' [data-img="'+key+'"]').click();
                const img=document.getElementById(id==='left'?'photo':'shape');
                if(!img.src.endsWith(x.images[key]))throw Error('wrong image');
                if (innerWidth>700||keys%25===0){await img.decode();if(!img.naturalWidth)throw Error('broken image')}
                nm++;
              }
            }
            keys++
          }return [keys,nm]
        }""")
        assert tested[0]==len(ds)
        assert not errors,errors[:3]
        print(width,tested,'view switches; no external requests; OK',flush=True)
        p.close()
    browser.close()
