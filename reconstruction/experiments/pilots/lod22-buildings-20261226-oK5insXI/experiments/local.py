from pathlib import Path
p=Path('src/views.py');s=p.read_text()
s=s.replace('    first=src(case[\'frames\']);source=',"""    first=src(case['frames'])
    if case.get('split'):
        token=digest(src(case['split']))
        need(j['files'][case['split']]==token,'changed split manifest')
        allow={e['rel_path'].replace('/','__')for e in load(src(case['split']))['photos'] if e['group']=='modeling'}
        dev=load(first/'dev_input.json')
        need(dev['batch']=='development_only' and dev['split']==digest(first/'split.json'),'development binding')
        hashes=dev['dense']
        need(set(by)==set(hashes) and set(by)<=allow,'role mismatch')
        dh={n:j['files'][e['depth']]for n,e in by.items()}
        image_root=src(case['image_root'])
    else:
        image_root=first/'mvs/images'
        source=""")
a=s.index("    hashes=load(first/'undistorted");b=s.index("    cams={}",a)
s=s[:a]+''.join('    '+line for line in s[a:b].splitlines(True))+s[b:]
s=s.replace("pic=first/'mvs/images'/n",'pic=image_root/n')
p.write_text(s)
p=Path('src/bind.py')
s=p.read_text().replace(" or conf.get('adapter')=='local'",'').replace(",'native_qa.json'",'')
p.write_text(s)
