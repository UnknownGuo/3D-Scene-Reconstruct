"""Validate the independent fastener derivative against its frozen parent."""
from registry4 import *
from audit4 import verify_file
from fittings4 import compare
from ownership4 import read_release,read_assembly,write
import sys

def verify(parent='physical',label='hardware'):
    src,base=read_release(parent);dst,held=read_release(label)
    identity=digest(dst/'locked.json')
    report=load(dst/'fittings.json')
    need(digest(src/'locked.json')==held['parent_lock']==report['parent'] and held['original']==parent,'parent drift')
    need(digest(dst/'fittings.json')==held['fittings']and base['keys'].keys()==held['keys'].keys()and base['kinds']==held['kinds'],'output drift')
    table=load(D/'docs'/('contact_'+label+'.json'));need(table['release']==identity,'wrong contact checks')
    added=Counter();counts=Counter();files=[];changed=0
    for k,ref in base['keys'].items():
        source=load(src/k/'assembly.json')
        m,h,objects=read_assembly(dst,held,k)
        need(digest(src/k/'assembly.json')==ref['assembly']and digest(src/k/'geometry.npz')==ref['geometry']==m['geometry'],'original changed')
        need([i['id'] for i in objects]==[q['id']for q in table['rows'][k]],'contact index')
        need(sum(i['parts']for i in table['rows'][k])==m['parts'],'part inventory')
        compare(source,m)
        if k in report['rows']:
            changed+=1
            need(m['fittings']['parent']==ref['assembly'],'derivation record')
            leaf={o['id']:o for o in objects if 'fittings'in o}
            need(list(leaf)==[r['id']for r in report['rows'][k]],'wrong hardware groups')
            for rec in report['rows'][k]:
                o=leaf[rec['id']]
                tail=o['parts'][o['fittings']['first_added']:]
                need(len(tail)==rec['count']and Counter(p['name'] for p in tail)==rec['added'],'added hardware')
                added.update(p['name']for p in tail);counts[o['kind']]+=1
        else:need(ref==held['keys'][k],'unrequested change')
        files.append(verify_file(dst/k/'Building.blend',held,identity,[k]))
    sites=sorted({k.split('/')[0]for k in held['keys']})
    for s in sites:files.append(verify_file(dst/s/'Scene.blend',held,identity,[k for k in held['keys'] if k.startswith(s+'/')]))
    c=table['summary'];total=sum(r['parts'] for r in held['keys'].values())
    need(c.get('meshes',0)==total and c.get('bad',0)==0 and c.get('feet',0)==c.get('contacts',0),'topology or anchor mismatch')
    need(c.get('touch_loose',0)==0 and c.get('multi',0)==0,'assembly connectivity requires review')
    need(dict(buildings=changed,groups=counts,added=added,parts=total)==held['summary']==report['summary'],'summary differs')
    stamp=dict(source=held['parent_lock'],label=label,lock=identity,files=len(files),verified_at=now(),max_part_io_m=max(r['max_part_io_m'] for r in files),
        counts=held['summary'],contact=c,unscored=True,formal=False)
    write(dst/'verified.json',stamp)
    print('DERIVATIVE CHECKED',len(files),'files',changed,'buildings with fittings',total,'parts',counts,added,flush=True)
if __name__=='__main__':verify(*sys.argv[1:])
