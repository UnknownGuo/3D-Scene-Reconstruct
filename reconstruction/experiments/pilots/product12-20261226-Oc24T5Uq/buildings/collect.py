"""Combine archived attempts on identical input domains and verify immutable files."""
from trials import *
def combine(s,dst):
    src=M/'rerun4/reviews'/s;data=load(src/'ready.json');d=dst/'reviews'/s
    for k in data['ids']:
        file=k+'.json';r=load(src/file);r['sources']={'rerun4':sha(src/file)}
        for ns in ['extra4','local4','adj4','rim4','keep4']:
            path=M/ns/'reviews'/s/file
            if not path.exists():continue
            a=load(path)
            for field in ('id','site','terrain','observations','base_sha','base'):
                need(r[field]==a[field],('unequal fixed controls',s,k,field,ns))
            r['sources'][ns]=sha(path);r['trials'].extend(a['trials'])
        need(len({t['mode']for t in r['trials']})==len(r['trials']),'duplicate method')
        for t in r['trials']:
            if not t['eligible']:continue
            need(not t['reasons'] and t['better'] and t['generated'] and sha(t['file'])==t['sha256'],'stale review')
            q=read(t['file'])
            if len(split(q['v'],q['f']))!=1:
                t['eligible']=False;t['reasons'].append('separated_components')
            need(t['quality']['ok'] and t['quality_float32']['ok'] and not t['neighbors']['intersections'],'volume')
        save(d/file,r)
    print(s,len(data['ids']))
    save(d/'ready.json',data)
if __name__=='__main__':
    for s in sys.argv[1:]:combine(s,M/'final4')
