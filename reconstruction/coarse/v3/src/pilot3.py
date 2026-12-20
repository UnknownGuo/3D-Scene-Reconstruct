from land import *
def controls():
    y,x=np.mgrid[-50:51,-50:51]*.5
    area=(x*x+y*y)>9
    r=np.array([50]);k=np.full_like(x,2)
    def predict(z,b):return fit(r,r,z,area,b,k)
    no=np.zeros_like(area)
    res=predict(.12*x+.08*y+7,no)
    assert res['status'][0]==2 and abs(res['pred'][0]-7)<.001
    for direction in [x,y,x+y,x-y]:
        assert predict(np.where(direction<0,1.,4.),no)['status'][0]==0
    assert predict(y*.01,(x==0))['status'][0]==0
    assert predict(x*.01,x<0)['status'][0]==0
def pilot():
    controls()
    d=inputs();cat=d['f']['cat'];valid=d['strong']
    used=np.zeros_like(valid);windows=[];scores=[]
    for k in (2,4,5):
        m=valid&(cat==k)
        score=nd.uniform_filter(m.astype(float),size=160,mode='constant')
        score[:85]=score[-85:]=0;score[:,:85]=score[:,-85:]=0
        score[nd.maximum_filter(used,161)]=0
        r,c=np.unravel_index(score.argmax(),m.shape)
        win=np.s_[r-80:r+80,c-80:c+80]
        assert not used[win].any()
        used[win]=True;windows.append([r,c])
        results=[]
        for radius in (2,4,6):
            # Disjoint circular patches, grouped for each trial; no height from a hidden location.
            local=np.zeros_like(used);local[win]=True
            yy,xx=np.indices((160,160))
            local[win]=((yy%40-20)**2+(xx%40-20)**2<=(2*radius)**2)
            i,j=np.nonzero(local&m)
            hidden=d['a']&~local
            q=fit(i,j,np.where(local,np.nan,d['z']),hidden,d['block'],cat)
            ok=q['status']==2
            err=abs(q['pred'][ok]-d['z'][i[ok],j[ok]])
            results.append(err)
            row=dict(k=k,radius=radius,all=len(i),count=len(err),p90=np.percentile(err,90) if len(err) else None)
            print(row);scores.append(row)
        e=np.concatenate(results)
        assert len(e)>100 and np.percentile(e,90)<=.30
    # Include an actual gap-rich window as well as the three controls.
    score=nd.uniform_filter((d['inside']&~d['block']).astype(float),size=160)
    r,c=np.unravel_index(score.argmax(),used.shape)
    used[max(0,r-80):r+80,max(0,c-80):c+80]=True;windows.append([r,c])
    q=run(d,used);i,j=q['r'],q['c'];yes=q['status']>0
    m=np.zeros_like(used);m[i[yes],j[yes]]=True
    assert m.any() and not (m&(~used|d['block']|d['exterior']|d['f']['domain']|~d['d']['valid'])).any()
    assert np.isfinite(q['pred'][yes]).all() and not q['free'][yes].any()
    outcome=dict(windows=windows,tests=scores,area=(d['inside']&used).sum()/4,added=m.sum()/4,reliable=(q['status']==2).sum()/4)
    print('trial',windows,outcome['area'],outcome['added'],outcome['reliable'])
    outcome.update(inputs={k:sha(wk/k) for k in ['base.npz','ground.npz','map.npz','sight.npz','support.npz','floor.npz','elevated.npz','terrain.npz']},code=sha('src/land.py'),test=sha(__file__),plan=sha('checks/plan.md'),grade=sha(before/'grade.npz'))
    dump('checks/pilot.json',outcome)
if __name__=='__main__':pilot()
