from rays4 import *
def needs_expansion(r):
    valid=np.isfinite(r.dz) & (r.d['counts']>=1)
    negative=(r.dz<-.56)&(r.dz>-5.)&valid
    major=np.abs(r.Z-r.zz)<.12
    return major.sum()>.53*r.mask.sum() and (negative&major).sum()*r.s**2>5.2 and negative.sum()>.098*valid.sum()
def check_case(key):
    q=DATA/key
    if (q/'wide.json').exists():return
    r=Roof(q)
    extra=needs_expansion(r)
    if extra:process(key,False,3.9)
    commit(q/'wide.json',dict(extended=bool(extra)))
if __name__=='__main__':
    names=sys.argv[1:] or readlist()
    for k in names:
        if '/' in k:check_case(k)
        else:
            for key in readlist():
                if key.startswith(k+'/'):check_case(key)
