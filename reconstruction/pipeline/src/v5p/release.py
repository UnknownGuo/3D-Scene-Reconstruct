"""Write or verify the private V5 revision manifest. Keep prior archives immutable."""
from basis import *
def manifest():
    files={}
    def add(path):files[str(path.relative_to(P))]=sha(path)
    add(P/'releases/v5-01/manifest.json')
    for sub in [P/'src/v5p',P/'tests/v5p',P/'configs/v5p',DEST/'reader',DEST/'reader/media']:
        for path in sub.iterdir():
            if path.is_file():add(path)
    views=0;frames=0
    for s in sites:
        r=target(s)
        for p in r.iterdir():
            if p.is_file() and p.suffix in ['.json','.npz','.blend','.png','.npy','.webp'] and p.name!='edit-test.blend':add(p)
        for p in (r/'cars').glob('*.png'):add(p)
        a=load(r/'qa.json');m=load(r/'compare.json');ui=load(r/'V5.ui.json')
        assert a['sha']==sha(r/'V5.blend') and not a['errors'] and ui['2']['visible']==a['objects']
        assert load(r/'domain.json')==load(baseline(s)/'domain.json')
        views+=len(m['frames']);frames+=len(load(r/'domain.json')['views'])
        for v in m['frames']:
            for key in ['old','paint','v5','off','photo','cloud']:
                assert (DEST/'reader/media'/(s+'-'+str(v['view'])+'-'+key+'.webp')).is_file()
    assert views==23 and frames==360
    return dict(files=files,development_only=True,views=views,registered=frames)
if __name__=='__main__':
    info=manifest();path=DEST/'manifest.json'
    if sys.argv[1:]==['--create']:
        with path.open('x') as f:json.dump(info,f,sort_keys=True,ensure_ascii=False,indent=1)
    assert load(path)==info
    print('checked',len(info['files']),'files',info['views'],'matched views',info['registered'],'registered views')
