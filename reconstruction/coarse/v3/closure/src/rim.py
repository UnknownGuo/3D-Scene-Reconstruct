from solve import *
# Extend one cell under polygon footprints where the discretized exclusion edge
# can show through at oblique angles. Keep the previous heights exactly.
def rim():
 a,h,v=context();g=a['g'];d=a['d']
 first=None
 for which in ['model','work']:
    s=Scene();s.work=root/which/'A'
    f=dict(np.load(s.work/'ground.npz'));domain=f['domain']
    band=f['building']&~domain&d['valid']&nd.binary_dilation(d['valid']&~f['building'],structure=st)
    assert not (band&h).any()
    if first is None:first=band
    else:assert np.array_equal(first,band)
    r,c=np.where(band);u=vertices(g,r,c)
    used=np.zeros((g.h+1)*(g.w+1),bool);used[u]=True
    prior,old=split_old(s,g,used.reshape(g.h+1,g.w+1))
    info={m['id']:m for m in get(s.work/'terrain.json')}
    for row,*_ in prior:row['source']=info[row['id']]['source']
    rawfloor=np.load(s.work/'floor.npz')['z']
    known=domain&d['valid']&np.isin(f['cat'],[2,4,5])
    idx=nd.distance_transform_edt(~known,return_indices=True,return_distances=False)
    cat=f['cat'][tuple(idx)];trend=rawfloor[tuple(idx)][band]
    Z=smooth(u,old.ravel(),trend,trend,trend*0)
    mid=Z[u[:,[0,2]]].mean(1)
    ext=list(meshes(g,band.astype('u1')*3,cat,Z,s.config['tile_m']))
    for row,*_ in ext:
        row.update(id='J'+row['id'][1:],source='closure',semantic_id=0,view_color=True,wall_edge=True)
    groupfile(s,'terrain',prior+ext)
    f['domain']=domain|band;f['grade'][band]=mid;f['cat'][band]=cat[band];f['under'][band]=True;f['estimated_class'][band]=True
    np.savez(s.work/'ground.npz',**f)
    np.savez(cd/('wall_'+which+'.npz'),mask=band,z=mid)
    if which=='model':test_ground(s)
    m,k,z=bird(s,['terrain'],g)
    assert np.array_equal(m,f['domain']) and np.array_equal(k,f['cat']) and not (m&~d['e']).any()
    assert abs(z[domain]-rawfloor[domain]).max()<.00025 and abs(z[band]-mid).max()<.00025
    assert np.array_equal(m&~d['valid'],(d['e']&~d['valid']) if which=='work' else np.zeros_like(m))
    print(which,'edge overlap only',band.sum()/4,'seams',seams(g,m,decode(s,'terrain')))
    np.savez(s.work/'floor.npz',z=z)
if __name__=='__main__':rim()
