"""Drive the private file: report in an offline browser. Verify the same payload and resources on mobile and desktop."""
import sys,json,os,math,time
from pathlib import Path
from playwright.sync_api import sync_playwright
home=Path(os.environ['V4']);support=home/'docs';base=(home/'report/index.html').as_uri()
def trial(browser,w,h,full):
    context=browser.new_context(viewport=dict(width=w,height=h),offline=True,locale='zh-CN',has_touch=w<620)
    p=context.new_page();p.set_default_timeout(14500)
    fail=[];p.on('pageerror',lambda e:fail.append(str(e)))
    p.on('request',lambda evt:fail.append(evt.url)if not evt.url.startswith(('file:','data:'))else None)
    p.on('requestfailed',lambda evt:fail.append([evt.url,evt.failure])if evt.failure!='net::ERR_ABORTED'else None)
    p.on('console',lambda e:fail.append(e.text)if e.type=='error'else None)
    def until(predicate,arg=None):
        # Playwright wait_for_function uses eval inside the page, blocked by the private file's CSP.
        expr='('+predicate+')(arg)'if predicate.startswith('k=>')else '('+predicate+')'
        t=time.monotonic()
        while True:
            if p.evaluate('(arg)=>('+expr+')',arg):return
            if fail or time.monotonic()-t>18:raise AssertionError((predicate,fail))
            p.wait_for_timeout(85)
    def snap(name):
        p.screenshot(path=support/('test_'+name+'_'+str(w)+'.png'),animations='disabled')
    def strict():
        assert p.evaluate('document.documentElement.scrollWidth')<=w,(w,p.evaluate('document.documentElement.scrollWidth'))
        assert not fail,fail[:3]
    def show(k):
        p.evaluate('(k)=>pick(k)',k)
        until('k=>cur && cur.key==k && document.getElementById("model").complete && document.getElementById("model").naturalWidth>0 && document.getElementById("photo").complete && document.getElementById("photo").naturalWidth>0',arg='/'.join(k.split('/')[:2]))
        p.evaluate('Promise.all([...document.querySelectorAll("#unitgrid img")].filter(o=>o.offsetParent).map(i=>i.decode()))')
    p.goto(base,wait_until='domcontentloaded')
    try:
        until('document.getElementById("subject").textContent.includes("B082")')
        p.evaluate('Promise.all([...document.querySelectorAll("header img,#photo,#model,#unitgrid img")].map(i=>i.decode()))')
        snap('start');strict()
        assert p.locator('#building option').count()==68 and p.locator('#kindFilter option').count()==14
        assert p.locator('#gallery .card').count()==15 and p.locator('#examples .proof').count()==8
        show('b_block/B004');snap('view')
        p.locator('#split').focus();p.keyboard.press('Home');assert p.locator('#split').input_value()=='0'
        p.keyboard.press('End');assert p.locator('#split').input_value()=='100'
        p.keyboard.press('ArrowLeft')
        for side,img in [('left','photo'),('right','model')]:
            buttons=p.locator('#'+side+'tabs button').evaluate_all('els=>els.map(a=>a.dataset.view)')
            for name in buttons:
                p.locator('#'+side+'tabs [data-view="'+name+'"]').click()
                if name in ('orbit','partorbit'):
                    until('turnSource && turnSource.complete && turnSource.naturalWidth===2664')
                    p.locator('#turnNext').click();assert p.locator('#turn').input_value()=='1'
                    p.locator('#orbit').focus();p.keyboard.press('ArrowRight')
                    assert p.locator('#degrees').inner_text()=='45°'
                    rect=p.locator('#orbit').bounding_box();x=rect['x']+rect['width']*.7;y=rect['y']+rect['height']*.5
                    p.mouse.move(x,y);p.mouse.down();p.mouse.move(x-90,y,steps=3);p.mouse.up()
                    assert p.locator('#turn').input_value()!='2'
                else:
                    p.evaluate('id=>document.getElementById(id).decode()',img)
                    assert p.locator('#'+img).evaluate('i=>i.naturalWidth')>0
                strict()
        p.locator('#righttabs [data-view="v4"]').click();p.locator('#dots').check()
        p.wait_for_selector('#pins button');p.locator('#pins button').last.click(force=True)
        assert p.locator('#unit').input_value()!=''
        p.locator('#nextUnit').click()
        p.locator('#unitgrid button').first.click()
        p.wait_for_selector('#zoom[open] #largeUnit');p.keyboard.press('Escape')
        p.locator('#photoOpen').click()
        p.wait_for_selector('#zoom[open] #large');p.locator('#dismiss').click()
        p.locator('#objectList summary').click()
        until('document.querySelectorAll("#objects tbody tr").length===127')
        show('village_farm/B061/F0002');assert p.locator('.gridpv i').count()==21 and p.locator('.gridpv i.missing').count()==1
        snap('unit');strict()
        show('plymouth/B077');assert p.locator('#core').is_hidden() and '全部撤回'in p.locator('#status').inner_text()
        show('vineyard/B002');assert '没有登记'in p.locator('#story').inner_text()
        assert p.locator('[data-view="residual"]').count()==0
        p.evaluate('location.hash="catalog"');p.locator('#query').fill('B082')
        assert p.locator('#gallery .card').count()==2
        p.locator('#siteFilter').select_option('village_farm')
        assert p.locator('#gallery .card').count()==1
        p.locator('#reset').click();p.locator('#effectFilter').select_option('regressed')
        assert '33 / 180'in p.locator('#hits').inner_text()
        p.locator('#siteFilter').select_option('industrial')
        assert p.locator('#gallery .card').count()==5
        p.locator('#reset').click();p.locator('#stateFilter').select_option('absent');assert '68 / 180'in p.locator('#hits').inner_text()
        p.locator('#stateFilter').select_option('new');assert '45 / 180'in p.locator('#hits').inner_text()
        p.locator('#reset').click();p.locator('#mapSite').select_option('plymouth');assert p.locator('#map path').count()==87
        p.locator('#nextPage').click();assert '2 / 12'in p.locator('#number').inner_text()
        p.evaluate('document.getElementById("catalog").scrollIntoView()');snap('catalog');strict()
        p.locator('#map path').first.focus();p.keyboard.press('Enter');until('cur.site==="plymouth"')
        p.locator('#resultMode').select_option('vineyard');assert not p.locator('#bars .strip').count()
        p.locator('#resultMode').select_option('wide')
        for field in ('whole','mounted','wall','host_change','union'):
            p.locator('#metricMode').select_option(field);assert p.locator('#bars .strip').count()==8
        p.locator('#resultMode').select_option('all')
        p.evaluate('document.getElementById("results").scrollIntoView()');snap('results');strict()
        p.locator('#mapToggle').click()
        assert not p.locator('#layoutmap').is_visible() and p.locator('#mapToggle').inner_text()=='显示场景图'
        p.locator('#mapToggle').click()
        assert p.locator('#layoutmap').is_visible() and p.locator('#mapToggle').inner_text()=='收起场景图'
        if p.evaluate('!!data.hardware'):
            p.evaluate('document.getElementById("hardware").scrollIntoView()')
            assert p.locator('#hardViews img').count()==2
            p.evaluate('Promise.all([...document.querySelectorAll("#hardViews img")].map(i=>i.decode()))')
            snap('hardware');strict()
            p.locator('#hardViews button').last.click();p.wait_for_selector('#zoom[open] #large')
            p.keyboard.press('Escape')
            p.locator('#hardcheck summary').click()
            assert p.locator('#hardcheck .links a').count()==32
            show('industrial/B046/F0006');assert '补件版' in p.locator('#unitfacts').inner_text()
            assert p.locator('#subject').inner_text()
        if p.evaluate('!!data.extras'):
            assert p.locator('#xSelect option').count()==29 and p.locator('#xHero').is_visible()
            assert p.locator('#xGroup a').count()==9
            if p.evaluate('!!data.paired'):
                assert p.locator('#xClassTable tbody tr').count()==5 and p.locator('#xAllTable tbody tr').count()==4
                assert p.locator('#xWorse a').count()==11
                p.evaluate('document.getElementById("xDiag").scrollIntoView()')
                snap('paired');strict()
                p.locator('#xDiag summary').click()
                p.locator('#xWorse a').first.click()
                until('document.querySelector("#xInfo .flag.warn")!==null')
                p.locator('#xDiag summary').click()
            show('plymouth/B065');p.locator('#story a[href^="#extra/"]').click()
            until('document.getElementById("xSelect").value==="plymouth/B065"')
            assert p.locator('#xUnit option').count()==6 and p.locator('#xPins button').count()==6
            p.locator('#xPins button').last.click()
            until('document.getElementById("xUnit").value==="R0006"')
            p.locator('#xNext').click()
            until('document.getElementById("xUnit").value==="R0001"')
            p.locator('#xPrev').click();until('document.getElementById("xUnit").value==="R0006"')
            p.locator('#xSelect').select_option('village_farm/B047')
            until('document.querySelectorAll("#xUnit option").length===2')
            assert '采光框'in p.locator('#xInfo').inner_text()
            p.evaluate('Promise.all([...document.querySelectorAll("#extraBoard img")].map(i=>i.decode()))')
            p.evaluate('document.getElementById("extraBoard").scrollIntoView()')
            snap('extra');strict()
            p.locator('#xImages button').last.click()
            p.wait_for_selector('#zoom[open] #large');p.keyboard.press('Escape')
            p.locator('#xUnit').select_option('R0002')
            until('document.getElementById("xInfo").textContent.includes("盖板")')
            p.locator('#xLocation summary').click()
            assert 'detailed/village_farm/B047/Building.blend'in p.locator('#xPaths').inner_text()
            p.locator('#xLocation summary').click()
            p.evaluate('location.hash="extra/plymouth/B006/R0008"')
            until('document.getElementById("xUnit").value==="R0008"')
            assert p.locator('#xPins button').count()==9 and p.locator('#xImages img').count()==4
            p.locator('#xOpen').click();p.wait_for_selector('#zoom[open] #large')
            p.keyboard.press('Escape')
            if full:
                xs=p.evaluate('Object.entries(data.extras.rows).flatMap(([k,r])=>r.extra.map(u=>[k,u.id]))')
                assert len(xs)==74 and len(set(k for k,j in xs))==29
                for k,i in xs:
                    p.evaluate('q=>xShow(q[0],q[1])',[k,i])
                    assert p.locator('#xUnit').input_value()==i and p.locator('#xSelect').input_value()==k
                    assert p.locator('#xPins .sel').count()==1 and p.locator('#extraBoard img').count()==5
                    p.evaluate('Promise.all([...document.querySelectorAll("#extraBoard img")].map(i=>i.decode()))')
                    strict()
                print('EXTRA PAGES',len(xs),len(set(k for k,i in xs))+4*len(xs),'media',flush=True)
        if p.evaluate('!!data.envelope'):
            assert p.locator('#eSelect option').count()==30
            assert p.locator('#eSites tbody tr').count()==8 and p.locator('#eTypes tbody tr').count()==4
            assert p.evaluate('data.envelope.files===185&&data.envelope.photos===87')
            assert p.locator('#eList .links a').count()==83
            assert '119' in p.locator('#eMain').inner_text()
            p.locator('#eScope').select_option('whole')
            assert '0.6509' in p.locator('#eMain').inner_text() and p.locator('#eList').is_hidden()
            p.locator('#eScope').select_option('expanded')
            assert '0.5702' in p.locator('#eMain').inner_text()
            p.evaluate("document.getElementById('latest').scrollIntoView()");snap('combined');strict()
            p.locator('#eList').evaluate("el=>el.parentElement.open=true")
            assert p.locator('#eList .links').first.locator('a').count()==35
            p.locator('#eList').evaluate("el=>el.parentElement.open=false")
            p.locator('#reset').click()
            for key,expected in [('latestYes',128),('latestNo',52),('addedLater',16),('roofPlus',29),('edgePlus',23)]:
                p.locator('#stateFilter').select_option(key)
                assert str(expected)+' / 180'in p.locator('#hits').inner_text(),key
            p.locator('#reset').click()
            for key,expected in [('latest_improved',95),('latest_regressed',35),('latest_unscored',48),('latest_same',2)]:
                p.locator('#effectFilter').select_option(key)
                assert str(expected)+' / 180'in p.locator('#hits').inner_text(),key
            p.locator('#reset').click()
            show('plymouth/B126')
            assert p.locator('#edition').input_value()=='last'
            assert 'v_plymouth_B126_full' in p.locator('#model').get_attribute('src')
            p.locator('#edition').select_option('main')
            until('document.getElementById("model").src.endsWith("/v4.webp")')
            assert 'overlay.webp' in p.locator('#layer').get_attribute('src')
            p.locator('#edition').select_option('last')
            p.locator('#righttabs [data-view="orbit"]').click()
            until('turnSource && turnSource.complete && turnSource.naturalWidth===2664&&turnSource.src.includes("v_plymouth_B126_spin")')
            p.locator('#turnNext').click()
            assert p.locator('#turn').input_value()=='1'
            p.locator('#story a[href^="#edge/"]').first.click()
            until('document.getElementById("eSelect").value==="plymouth/B126/J0001" && location.hash.includes("edge/")')
            p.evaluate('Promise.all([...document.querySelectorAll("#edgeBoard img")].map(i=>i.decode()))')
            assert p.locator('#edgeBoard img').count()==6
            p.evaluate('document.getElementById("edgeBoard").scrollIntoView()');snap('envelope');strict()
            p.locator('#eModels button').last.click();p.wait_for_selector('#zoom[open] #large')
            assert '六块支座'in p.locator('#modalName').inner_text()
            p.keyboard.press('Escape')
            p.locator('#eNext').click();until('document.getElementById("eSelect").value==="plymouth/B126/J0002"')
            p.locator('#ePrev').click();until('document.getElementById("eSelect").value==="plymouth/B126/J0001"')
            p.locator('#eSelect').select_option('b_block/B007/J0003')
            until('document.querySelectorAll("#edgeBoard img").length===5&&document.getElementById("eInfo").textContent.includes("未评分")')
            p.locator('#eShort a').nth(1).click()
            until('document.getElementById("eSelect").value==="plymouth/B081/P0001"')
            p.locator('#edgeBoard summary').click()
            assert 'envelope/plymouth/B081/Building.blend'in p.locator('#eSources').inner_text()
            p.locator('#edgeBoard summary').click()
            p.evaluate('Promise.all([...document.querySelectorAll("#edgeBoard img")].map(i=>i.decode()))')
            p.evaluate('document.getElementById("edgeBoard").scrollIntoView()');snap('coping');strict()
            if full:
                every=p.evaluate('EIndex.map(([k,o])=>[k,o.id,o.photos.length])')
                assert len(every)==30
                for k,i,nb in every:
                    p.evaluate('q=>eShow(q[0],q[1])',[k,i])
                    assert p.locator('#eSelect').input_value()==k+'/'+i and p.locator('#edgeBoard img').count()==3+nb
                    p.evaluate('Promise.all([...document.querySelectorAll("#edgeBoard img")].map(i=>i.decode()))')
                    strict()
                print('EXTERIOR PAGES',len(every),sum(3+t for k,i,t in every),'media',flush=True)
                assert p.evaluate('''async ()=>{
                 let list=Object.values(E.combined).filter(q=>q.view).flatMap(q=>Object.values(q.view.media));
                 for(let t=0;t<list.length;t+=6)await Promise.all(list.slice(t,t+6).map(async f=>{let el=new Image();el.src=xPath(f);await el.decode();if(!el.naturalWidth)throw Error(el.src)}));
                 return list.length;
                }''')==335
                print('COMBINED MEDIA',335,flush=True)
        if full:
            keys=p.evaluate('rows.map(t=>t.key)')
            seen=0;actual=0
            for i,key in enumerate(keys):
                show(key)
                report=p.evaluate("""async ()=>{const r=cur,actual=[...document.querySelectorAll('#lefttabs button,#righttabs button')].map(n=>n.dataset.view).filter(v=>v!=='compare');actual.push('card');
                 const sources=actual.map(i=>file(r,i)).concat(r.details.map(o=>stripPath(o)));
                 for(let t=0;t<sources.length;t+=5)await Promise.all(sources.slice(t,t+5).map(async src=>{let I=new Image();I.src=src;await I.decode();if(!I.naturalWidth)throw Error(src)}));
                 return [r.key,sources.length,r.details.length]}""")
                assert report[0]==key;seen+=report[1];actual+=report[2]
                strict()
                if (i+1)%30==0:print('Decoded',i+1,'keys',seen,'media',flush=True)
            assert len(keys)==180 and actual==1405
            print('ALL SAMPLE PAGES',len(keys),seen,actual,flush=True)
        for k in ('b_block/B005','village_farm/B082','industrial/B050','plymouth/B013','vineyard/B002'):
            show(k);strict()
        print('PASS',w,h,'errors',fail,flush=True)
    except Exception:
        snap('error');print('ERROR',fail[:6],p.url,flush=True);raise
    finally:context.close()
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-dev-shm-usage'])
    try:
        trial(b,1424,990,'--all'in sys.argv)
        trial(b,390,844,False)
        if '--all'in sys.argv:trial(b,768,980,False)
    finally:b.close()
