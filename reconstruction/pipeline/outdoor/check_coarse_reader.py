"""Exercise all local views using Chromium's offline mode, both desktop and phone widths."""
from pathlib import Path
import json, sys, hashlib
from urllib.parse import unquote, urlsplit
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parent
key=sys.argv[1]
folder=root/'reading_coarse'/key
report=folder/'三地粗模.html'
temp=root/'reader_checks'/('coarse-'+key)
temp.mkdir(exist_ok=True)
raw=report.read_text()
items=json.JSONDecoder().raw_decode(raw.split('const C=',1)[1])[0]
expected=int(sys.argv[2])
assert len(items)==expected
files=json.loads((folder/'checks.json').read_text())['files']
for file,h in files.items():
    path=folder/file
    assert path.resolve().is_relative_to(folder) and hashlib.sha256(path.read_bytes()).hexdigest()==h,file

with sync_playwright() as launch:
    browser=launch.chromium.launch(headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    for w,h in [(1440,970),(390,844)]:
        context=browser.new_context(offline=True,viewport=dict(width=w,height=h))
        problems=[]
        page=context.new_page()
        page.on('pageerror',lambda e:problems.append(str(e)))
        page.on('request',lambda r:problems.append(r.url) if r.url.startswith(('http:','https:'))else None)
        page.on('console',lambda m:problems.append(m.text)if m.type=='error' else None)
        page.goto(report.as_uri())
        page.wait_for_function("document.querySelector('#display').naturalWidth>0")
        assert page.locator('nav button').count()==expected
        for scene in items:
            name=scene['key']
            page.click('nav [data-key="'+name+'"]')
            assert page.inner_text('#title')==scene['name']
            assert page.locator('#mesh').get_attribute('href')==scene['files']['blend']
            assert page.locator('#spin').get_attribute('href')==scene['files']['view']
            for mode in ['scene','overhead','support','map','ui']:
                page.click('#modes [data-key="'+mode+'"]')
                page.wait_for_function("f=>{const i=document.getElementById('display');return i.complete&&i.getAttribute('src')===f&&i.naturalWidth>0}",arg=scene['files'][mode])
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
                if mode=='scene':
                    page.screenshot(path=str(temp/f'{name}-{w}.png'),full_page=True)
            page.click('summary')
            assert scene['digest'] in page.inner_text('#file')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
            assert not any(p in page.inner_text('body') for p in ('NaN','undefined','null'))
            for a in page.locator('a').all():
                href=urlsplit(a.get_attribute('href'))
                if not href.scheme:assert (folder/unquote(href.path)).is_file(),href
            page.click('summary')
            page.reload()
            page.wait_for_function("document.querySelector('#display').naturalWidth>0")
            assert page.inner_text('#title')==scene['name']
        assert not problems,problems
        print('verified',w,expected,'scenes',5*expected,'static views and links')
        context.close()
    browser.close()
