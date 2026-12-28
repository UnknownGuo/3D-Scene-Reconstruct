"""Only index and inspect the user-selected folder, before any GPU work."""
from ingest import *
def main():
    key,batch,folder=sys.argv[1:4];root=path_for(key,batch);raw=Path(folder).resolve()
    with exclusive(root,'sfm'):
        if (root/'source.json').exists():
            src,seq=verified(root)
            require(str(raw)==src['root'],'cache source directory changed')
            require({t['rel_path'] for t in src['files']}=={str(p.relative_to(raw)) for p in raw.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg')},'directory changed')
        else:src=stage(key,raw,root)
        if '--features' in sys.argv:
            from cameragroups import prepare
            prepare(root,src)
        else:log(src['counts'],src['resolutions'],src['origin']['source'])
if __name__=='__main__':main()
