"""Intersect unsupported crown growth only when the retained shape still covers the measured canopy.
The score sees no development tracks, survey crops or reference labels."""
from clockwork import *
from common import Scene,decode,groupfile,Grid
from space import Evidence
from geo import bird
from collections import Counter
def choose(dest):
    sp=Evidence();g=sp.g;s=Scene()
    area=dict(np.load(before/'zones.npz'));points=np.load(before/'leaf.npz')['p']
    rowsets={};scores={}
    for key in ['crownE','crownF']:
        s.work=V/'review'/key
        rowsets[key]=list(decode(s,'trees'))
        m,k,top=bird(s,['trees'],g)
        scores[key]=(m,top)
    out=[];check=[];used=0
    for u,v in zip(rowsets['crownE'],rowsets['crownF'],strict=True):
        m=u[0];assert m['id']==v[0]['id']
        take=False
        if v[0].get('boundary_clip',False):
            i=m['zone']
            p=points[area['order'][area['end'][i-1]:area['end'][i]:3]]
            p=p[~sp.free(p,True)]
            hit=[]
            for k in scores:
                valid,z=scores[k]
                hit.append((g.value(valid,p[:,:2],False)&(g.value(z,p[:,:2],-np.inf)>=p[:,2]-.40)))
            nd=hit[0].sum();lost=(hit[0]&~hit[1]).sum();take=nd>=12 and lost<=nd*.05
            check.append(dict(id=m['id'],take=take,n=nd,lost=lost))
        a,b,c,d=v if take else u
        used+=int(take)
        out.append(({k:z for k,z in a.items()if k not in ('v0','nv','f0','nf')},b,c,d))
    s.work=dest;dest.mkdir(exist_ok=True)
    dump(dest/'filter.json',check);print('retain containment',used,'of',len(check))
    groupfile(s,'trees',out)
if __name__=='__main__':choose(V/'review/crownG')
