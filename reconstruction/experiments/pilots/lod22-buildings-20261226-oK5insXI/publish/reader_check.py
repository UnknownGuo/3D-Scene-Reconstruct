"""Offline browser validation for the private report. No network or external page."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from urllib.parse import unquote,urlsplit
import json,sys,re
here=Path.cwd();docs=here/'docs';out=here/'checks'/'reader';out.mkdir(parents=True,exist_ok=True)
info=json.loads((here/'result.json').read_text())
def check():
 with sync_playwright()as lib:
    browser=lib.chromium.launch(args=['--disable-background-networking'])
    p=browser.new_page(viewport={'width':1360,'height':926},device_scale_factor=1,reduced_motion='reduce')
    errors=[];requests=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('requestfailed',lambda e:errors.append(e.url))
    p.on('request',lambda e:requests.append(e.url) if not e.url.startswith(('file:','data:')) else None)
    p.route('**/*',lambda r:r.continue_() if r.request.url.startswith(('file:','data:'))else r.abort())
    p.goto((docs/'index.html').as_uri());p.wait_for_function("document.querySelectorAll('#list tbody tr').length>1")
    p.evaluate("document.fonts.ready");p.screenshot(path=out/'desktop.png')
    def locate(q):return p.locator(q)
    def select(q,v):locate(q).select_option(value=v)
    def click(q):locate(q).click(timeout=5000)
    def total():return int(re.findall(r'共 (\d+) 条',locate('#count').inner_text())[0])
    assert total()==info['objects']
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
    verified=0
    for s in ['hall','tower','village','home']:
        click('[data-pilot="'+s+'"]')
        assert locate('#p-'+s).is_visible()
        sel='#p-'+s+' .frame'
        for opt in locate(sel+' option').all():
            v=opt.get_attribute('value');select(sel,v)
            images=locate('#p-'+s+' .imagegrid img')
            assert images.count()==(3 if v=='overview'else 4)
            p.evaluate("async k=>{for(const a of document.querySelectorAll('#p-'+k+' .imagegrid img')) {a.loading='eager';await a.decode()}}",s)
            verified+=images.count()
        select(sel,'0')
        if s=='hall':
            locate('#p-hall .imagegrid').scroll_into_view_if_needed()
            click('#p-hall .imagegrid .imagebutton >> nth=0')
            assert locate('#zoom').is_visible()
            p.keyboard.press('ArrowRight')
            assert '2 / 4' in locate('#picTitle').inner_text()
            p.keyboard.press('Escape')
            assert not locate('#zoom').is_visible()
        click('#p-'+s+' summary')
        sec=locate('#p-'+s+' details img')
        sec.evaluate("async img=>{img.loading='eager';await img.decode()}")
        sec.wait_for(state='visible',timeout=6000)
        assert sec.is_visible()
    click('[data-pilot="hall"]')
    p.evaluate("async()=>{for(const a of document.querySelectorAll('.photoTrace img'))await a.decode()}")
    scope=json.loads((here/'checks/trace_scope.json').read_text())
    assert f"{scope['major']['70'][0]:,}" in locate('#traceNumbers').inner_text()
    assert locate('#caption0').inner_text()!=locate('#caption1').inner_text()
    locate('.trace').screenshot(path=out/'bays.png')
    before=locate('#caption1').inner_text()
    select('#traceshape','4')
    assert before!=locate('#caption1').inner_text()
    click('#dots');assert not locate('.photoTrace canvas').first.is_visible()
    click('#dots');assert locate('.photoTrace canvas').first.is_visible()
    for v in ['both','5','all','6']:select('#tracearea',v)
    for k in ['1','2','4','3']:select('#tracecut',k)
    select('#traceshape','3')
    click('[data-open="plymouth-B014"]')
    assert '高低跨分层' in locate('#details').inner_text() and '开启本楼的 08 候选' in locate('#details').inner_text()
    p.keyboard.press('Escape')
    click('#show-tail');assert total()>=max(info.get('dropcount',0),1)
    tail=total();click('#reset')
    choice=json.loads((here/'checks/view10_scores.json').read_text())
    click('#only10');assert total()==choice['selected'];click('#reset')
    click('#no10');assert total()==choice['withheld'];click('#reset')
    click('[data-open="village_farm-B035"]');content=locate('#details').inner_text()
    t=json.loads((here/'batch/village_farm/review_view.json').read_text())
    miss=t['thresholds']['B035']['transitions']['review']['80']['miss']
    assert '10 号视图' in content and '漏击' in content and f'{miss:,}' in content
    p.keyboard.press('Escape')
    click('[data-open="b_block-B002"]')
    assert '上下分格诊断' in locate('#details').inner_text()
    p.keyboard.press('Escape')
    select('#status','main');assert total()==info['main']
    select('#status','option');assert total()==info['options_only']
    select('#status','allopts');assert total()==info['options']
    select('#status','kept');assert total()==info['preserved']
    click('#next');assert '17' in locate('#count').inner_text();click('#prev');click('#reset')
    select('#risk','absent');assert total()==info['buildings']-info['paired_views'];click('#reset')
    for s,d in info['scenes'].items():
        select('#site',s);assert total()==d['inventory'],(s,total())
    select('#site','plymouth');locate('#code').fill('b095');assert total()==1
    click('#list .cellbtn');assert 'B095'in locate('#heading').inner_text()
    p.evaluate("async()=>{for(const a of document.querySelectorAll('#details img'))await a.decode()}")
    p.screenshot(path=out/'plymouth.png');click('#details .imagebutton >> nth=0');assert locate('#zoom').is_visible()
    p.keyboard.press('Escape');p.keyboard.press('Escape');click('#reset')
    check=p.evaluate("""async()=>{let images=0,missing=[],keys=new Set()
        for (const x of data){
           let k=key(x);keys.add(k);openCase(k)
           let pics=Array.from(document.querySelectorAll('#details img'))
           if (pics.length!==x.fig.length)missing.push(k)
           for (const img of pics){try{await img.decode();images++}catch(err){missing.push(img.src)}}
           if(document.querySelector('#details').innerText.match(/NaN|undefined|null/))missing.push(k+' text')
           mod.close()
        }
        for(const img of document.querySelectorAll('main img')){img.loading='eager';try{await img.decode()}catch(err){missing.push(img.src)}}
        return {images,missing,records:keys.size}
    }""")
    assert not check['missing'] and check['records']==info['objects'],check
    p.set_viewport_size({'width':390,'height':844});p.evaluate('window.scrollTo(0,0)');p.screenshot(path=out/'mobile.png')
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),p.evaluate('document.documentElement.scrollWidth')
    click('[data-open="industrial-B045"]')
    assert p.evaluate("document.getElementById('modal').scrollWidth<=document.getElementById('modal').clientWidth+1")
    p.screenshot(path=out/'mobile-card.png')
    p.keyboard.press('Escape')
    assert not errors and not requests,(errors[:4],requests[:4])
    summary=dict(**check,display_slots=verified,drop_filter=tail,view10=choice['selected'],view10off=choice['withheld'],errors=errors,network=requests,viewport=[1360,390])
    (out/'verification.json').write_text(json.dumps(summary,indent=2))
    print('READER_QA',summary)
    browser.close()
if __name__=='__main__':check()
