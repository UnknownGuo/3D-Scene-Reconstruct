"""No new model calls; fresh numerical fitting and primary adjudication on immutable observations."""
from decide4 import *
def compare(k,p,q):
    a,b=p['objects'],q['objects']
    keys=[(x['candidate'],x['kind'],x['active'],x['choice']['selected'])for x in a]
    z=[(x['candidate'],x['kind'],x['active'],x['choice']['selected'])for x in b]
    need(keys==z,(k,'different assignments'))
    need(p['cuts']==q['cuts'] and p['deck']==q['deck'],(k,'different surfaces'))
    count=0
    for first,second in zip(a,b):
        need(first['candidate']==second['candidate']and len(first['parts'])==len(second['parts']),'different parts')
        for l,r in zip(first['parts'],second['parts']):
            need([l[v]for v in ('shape','name','mat')]==[r[v]for v in ('shape','name','mat')],'different primitive')
            for val in ('pos','rotation','size','vertices','triangles'):
                if val in l:need(np.allclose(l[val],r[val],atol=1e-7,rtol=0.),'geometry drift')
            count+=1
    return dict(key=k,parts_attempted=count,active=p['group_count'],selected_parts=p['parts'],choice_match=True,surface_match=True,geometry=True)
def replay(tag,targets):
    from ownership4 import read_release
    release,seal=read_release('physical')
    rows=readlist();need(targets and len(set(targets))==len(targets)and all(k in rows for k in targets),'unknown, duplicate or unregistered ID')
    root=working('replay_'+tag)
    root.mkdir(parents=True,exist_ok=False)
    reports=[]
    for k in targets:
        ref=working(seal['source'])/k/'plan.json';need(ref.is_file(),'no reference')
        before=load(ref);q=DATA/k
        need(before['inputs']=={t.name:digest(t)for t in q.glob('*.json')},'source changed')
        plan(k,root);m=load(root/k/'plan.json')
        reports.append(compare(k,before,m))
    write(root/'reproducibility.json',reports)
    print('MATCH',len(reports),'buildings',sum(a['selected_parts']for a in reports),'selected parts')
if __name__=='__main__':replay(sys.argv[1],sys.argv[2:])
