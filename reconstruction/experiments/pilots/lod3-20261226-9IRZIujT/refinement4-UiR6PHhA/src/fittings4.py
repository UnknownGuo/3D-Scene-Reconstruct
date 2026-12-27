"""A reversible inferred fastener layer. Never reads images, review scores or site-specific decisions.
Keep the complete, frozen original and all part indices unchanged. New parts only bridge
interfaces inside a single assembly. A separate lock and Blender export bind the derivative.
"""
from registry4 import *
from parts import Assembly
from partcheck4 import Hull,separation,inspect,EXACT
from ownership4 import read_release,read_assembly,output,write
from collections import Counter
import shutil,copy,os
import numpy as np

def center(p):return np.asarray(p['pos'],float)
def axis(p,i=2):return np.asarray(p['rotation'],float)[:,i]
def radius(p):return .5*float(p['size'][0])
def depth(p):return .5*float(p['size'][2])
def in_plane(t,n):return np.linalg.norm(t-n*(n@t))
def put(a,name,p,q,r,refs,notes):
    need(.003<r<.021 and .002<np.linalg.norm(q-p)<.08,'unlikely fastener')
    a.rod(name,'steel',p,q,r,True)
    x=Hull(a.parts[-1])
    need(x.closed,'unclosed fastener')
    margins=[separation(x,Hull(t))for _,t in refs]
    need(max(margins)<-1.e-5,'non-engaging mounting')
    notes.append(dict(role=name,joins=[i for i,_ in refs],largest_axis_gap_m=max(margins),basis='geometric interface prior'))
def door(parts,out,notes):
    leaves=[(i,p) for i,p in enumerate(parts)if p['name']=='door_leaf']
    for j,handle in enumerate(parts):
        if handle['name']!='handle':continue
        hit=[]
        for i,leaf in leaves:
            n=axis(leaf);q=center(handle)-center(leaf)
            if abs(float(n@axis(handle)))<.999:continue
            if np.any(np.abs(q@np.asarray(leaf['rotation'])[:,:2])+np.array(handle['size'][:2])*.5>np.array(leaf['size'][:2])*.5):continue
            if 0<n@q<.155:hit.append((i,leaf))
        need(len(hit)==1,'ambiguous handle leaf')
        i,leaf=hit[0]
        if separation(Hull(handle),Hull(leaf))<=EXACT:continue
        n=axis(leaf);gap=float(n@(center(handle)-center(leaf))-depth(handle)-depth(leaf))
        need(0<gap<.057,'unpaired door hardware')
        for side in [-1.,1.]:
            base=center(handle)+axis(handle,1)*(handle['size'][1]*.346*side)-n*depth(handle)
            put(out,'pull_mount',base-n*(gap+.0018),base+n*.0018,min(.009,.34*handle['size'][0]),[(i,leaf),(j,handle)],notes)
def guard(parts,out,notes):
    hubs=[(i,p)for i,p in enumerate(parts)if p['name']=='hub']
    rims=[(i,p)for i,p in enumerate(parts)if p['name']=='fan_ring']
    bars=[(i,p)for i,p in enumerate(parts)if p['name']=='fan_bar']
    if not bars:return
    grouped={}
    for j,bar in bars:
        choices=[(i,p)for i,p in hubs if in_plane(center(bar)-center(p),axis(p))<.0002 and abs(axis(bar)@axis(p))<.0001 and np.linalg.norm(center(bar)-center(p))<.057]
        need(len(choices)==1,'ambiguous guard centre')
        i,hub=choices[0]
        grouped.setdefault(i,[]).append((j,bar))
    for i,rods in grouped.items():
        hub=parts[i];n=axis(hub);root=center(hub)+n*depth(hub)
        matching=[(u,t)for u,t in rims if in_plane(center(t)-root,n)<.0002 and abs(axis(t)@n)>.9999 and np.linalg.norm(center(t)-root)<.10]
        need(len(matching)==1,'ambiguous guard rim')
        u,rim=matching[0]
        top=center(rim)+n*depth(rim)
        if all(separation(Hull(bar),Hull(hub))<=EXACT for j,bar in rods):continue
        end=max((center(b)-root)@n+radius(b) for _,b in rods)
        need(.001<end<.04,'guard boss height')
        put(out,'guard_boss',root-n*.0023,root+n*(end+.0012),min(.014,.38*radius(hub)),[(i,hub)]+rods,notes)
        # Tie both ends of each guard rod to the stationary outer edge of its own ring.
        for j,bar in rods:
            far=depth(bar)-.009
            need(.70*radius(rim)<far<.97*radius(rim),'guard tip outside rim')
            for sign in (-1,1):
                x=center(bar)+axis(bar)*(sign*far)
                q=x-n*((x-top)@n)
                put(out,'guard_spacer',q-n*.0018,x,.006,[(u,rim),(j,bar)],notes)
def supplement(o):
    target={'door':door,'hvac':guard}.get(o['kind'])
    if not target or not o['active']:return None
    parts=o['parts'];count=len(parts);out=Assembly(o['kind'],{});notes=[]
    target(parts,out,notes)
    if not out.parts:return None
    for i,t in enumerate(notes):t['part_index']=i+count
    o['parts']=parts+out.parts
    check=inspect(o)
    need(not check['bad']and check['touch']['islands']==1 and not check['touch']['loose'],'disconnected hardware after fitting')
    o['fittings']=dict(first_added=count,source='inferred',receipt=notes,rule='attach projecting grip to panel, tie guard to hub and ring',used_for_scoring=False)
    return dict(id=o['id'],kind=o['kind'],first=count,added=Counter(p['name']for p in out.parts),count=len(out.parts))
def compare(src,obj):
    a=copy.deepcopy(obj);a.pop('fittings',None)
    for o in a['objects']:
        if 'fittings'not in o:continue
        rec=o.pop('fittings')
        n=rec['first_added'];suffix=o['parts'][n:]
        need(len(suffix)==len(rec['receipt'])and not rec['used_for_scoring'],'missing fitting')
        for ix,(p,t)in enumerate(zip(suffix,rec['receipt'])):
            need(p['basis']=='prior'and p['source']=='inferred'and p['name']==t['role'] and ix+n==t['part_index'],'untraceable fitting')
            need(p['name']in ('pull_mount','guard_boss','guard_spacer')and p['shape']=='cylinder' and p['mat']=='steel','wrong fitting')
            need(t['joins']and all(0<=j<n and separation(Hull(p),Hull(o['parts'][j]))<-.00001 for j in t['joins']),'incomplete assembly')
        o['parts']=o['parts'][:n]
        a['parts']-=len(suffix)
    need(a==src,'changed pre-existing part')
def fit(label,tag):
    src,seal=read_release(label);dst=output(tag)
    need(src!=dst and not seal.get('parent_lock'),'fit requires original')
    parent=digest(src/'locked.json')
    if (dst/'locked.json').exists():
        _,other=read_release(tag)
        need(other['parent_lock']==parent and other['fittings']==digest(dst/'fittings.json'),'fitted release drift')
        for k in seal['keys']:read_assembly(dst,other,k)
        print('Verified existing fitted release',tag,flush=True);return
    dst.mkdir(exist_ok=True,parents=True)
    fitted=copy.deepcopy(seal);counts=Counter();changed=Counter();rows={};parts=0
    shutil.copyfile(src/'ownership.json',dst/'ownership.json')
    for seq,k in enumerate(seal['keys']):
        a,_,objects=read_assembly(src,seal,k)
        built=[r for r in (supplement(o)for o in objects)if r]
        units=sum(o['count']for o in built)
        if built:
            rows[k]=built
            for rec in built:counts.update(rec['added']);changed.update([rec['kind']])
            a['fittings']=dict(parent=seal['keys'][k]['assembly'],added=units,source='inferred',scoring='original lock only')
            a['parts']+=units
        part=dst/k;part.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src/k/'geometry.npz',part/'geometry.npz')
        if built:write(part/'assembly.json',a)
        else:shutil.copyfile(src/k/'assembly.json',part/'assembly.json')
        need(digest(part/'geometry.npz')==seal['keys'][k]['geometry'],'host changed')
        compare(load(src/k/'assembly.json'),load(part/'assembly.json'))
        fitted['keys'][k].update(assembly=digest(part/'assembly.json'),parts=a['parts'])
        parts+=a['parts']
        if (seq+1)%20==0:print(now(),seq+1,'buildings',sum(counts.values()),'added',flush=True)
    need(parts==sum(m['parts']for m in seal['keys'].values())+sum(counts.values()),'count mismatch')
    stats=dict(buildings=len(rows),groups=changed,added=counts,parts=parts)
    write(dst/'fittings.json',dict(parent=parent,summary=stats,rows=rows,modeling_only=True,formal=False))
    fitted.update(parent_lock=parent,original=label,attached=now(),fittings=digest(dst/'fittings.json'),summary=stats,
        evaluation_policy='Unscored hardware derivative. All reported review scores apply only to the unchanged parent release.')
    write(dst/'locked.json',fitted)
    print('FITTED',stats,digest(dst/'locked.json'),flush=True)
if __name__=='__main__':fit(*sys.argv[1:3])
