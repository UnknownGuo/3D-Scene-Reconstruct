from registry4 import *
def use_glass(q):
    return not load(q/'pvmaps.json')and any(o['kind']in ('skylight','pv_array')and o['confidence']>=70 and len(o.get('box',[]))==4
        for tag in ('roof','discover','second') for o in load(q/(tag+'.json'))['objects'])
def scan_keys():
    selected=[]
    for k in readlist():
        q=DATA/k
        if use_glass(q):
            data=load(q/'ortho.json');s=data['step']
            for tag in ('roof','discover','second'):
                proposed=load(q/(tag+'.json'))['objects']
                if any(o['kind']in('skylight','pv_array')and o['confidence']>=70 and len(o['box'])==4 and
                  np.prod((np.array(o['box'][2:])-o['box'][:2])*data['shape'][::-1]*s/1000.)>7. for o in proposed):
                    selected.append(k);break
    return selected
if __name__=='__main__':
    from decide4 import process
    keys=scan_keys();commit(R/'glazed_scope.json',keys)
    print(now(),keys)
    process('trialB',keys)
