"""Re-fit paired jambs and lintels in the new off-axis projection.
Observations from the original image may be repositioned onto a rigid liner. Never use a folded leaf.
"""
from bay_grid4 import *
from scipy.ndimage import uniform_filter1d,gaussian_filter1d
def edges(raw,mask,first,lo,hi,scale,central,free_foot=False):
    # Positive signal on the outside of a dark panel, inside lower than outside.
    band=np.arange(lo,hi+1)
    ns=raw.shape[0];gap=int(np.clip(round(.074/(scale/160)),2,7))
    profile=gaussian_filter1d(raw,.64,axis=2)
    ys=np.linspace(central[0],central[1],39).astype(int)
    inside=np.clip(band[:,None]+first*np.arange(1,gap+2)[None],0,240)
    outside=np.clip(band[:,None]-first*np.arange(1,gap+2)[None],0,240)
    a=profile[:,ys][:,:,inside];b=profile[:,ys][:,:,outside]
    ok=mask[:,ys][:,:,inside].all(3)&mask[:,ys][:,:,outside].all(3)
    change=b.mean(3)-a.mean(3)
    strength=(.5*(change>14)+.5*np.clip((change-3)/58,0,1))*ok
    per=strength.mean(1)
    # One witness can never determine the joint score.
    best=np.sort(per,axis=0)
    if ns<2:return []
    score=.48*best[-2]+.3*best[-min(3,ns):].mean(0)+.22*per.mean(0)
    prior=40 if first>0 else 200
    costs=score-abs(band-prior)*.0034
    order=np.argsort(-costs);options=[]
    for j in order:
        x=int(band[j])
        if score[j]<.108:continue
        if any(abs(r['pos']-x)<4 for r in options):continue
        options.append(dict(pos=x,vote=per[:,j],score=score[j],reward=costs[j]))
        if len(options)>=5:break
    if free_foot:options.append(dict(pos=200,vote=np.zeros(ns),score=0.,reward=.0))
    return options
def fit_set(a,patch):
    garage=a['kind']in ('garage','shutter');gate=garage or a['kind']=='door'
    pix=patch['rgb'];mask=patch['valid'];dz=patch['dz']
    gray=pix[...,0]*.114+pix[...,1]*.587+pix[...,2]*.299
    # Missing depth is not itself an obstruction, but cannot be a supporting observation either.
    ok=mask&(~np.isfinite(dz)|(dz>-.70))
    w=a['W'];h=a['H']
    # Search in a small neighborhood of the semantic box, allowing an adjacent bay to appear at the margin.
    L=edges(gray,ok,1,12,77,w,[65,175])
    R=edges(gray,ok,-1,163,228,w,[65,175])
    gray1=gray.transpose(0,2,1);ok1=ok.transpose(0,2,1)
    Y=edges(gray1,ok1,1,12,72,h,[64,176])
    T=edges(gray1,ok1,-1,168,224,h,[64,176],gate)
    if not(L and R and Y and T):return dict(deny='poor silhouette',sets=[len(z)for z in (L,R,Y,T)])
    import itertools
    best=None
    for l,r,y,t in itertools.product(L,R,Y,T):
        x0,x1,y0,y1=l['pos'],r['pos'],y['pos'],t['pos']
        W=(x1-x0)/160;H=(y1-y0)/160
        if not .665<W<1.19 or not .70<H<1.21 or W*H<.575:continue
        if max(abs(x0+x1-240),abs(y0+y1-240))>59:continue
        if x1-x0<103 or y1-y0<106:continue
        horizontal=np.minimum(l['vote'],r['vote']);vertical=y['vote']if gate else np.minimum(y['vote'],t['vote'])
        matched=np.minimum(vertical,horizontal)
        side=(horizontal>.152)&(vertical>.123)
        cues=[z['score']for z in [l,r,y,t]];required=cues[:3]if gate else cues
        score=l['reward']+r['reward']+y['reward']+(.34 if gate else .85)*t['reward']
        score+=np.sort(matched)[-2:].sum()*.56+.65*min(required)+min(3,side.sum())*.13-.74*(abs(W-1)+abs(H-1))
        if best is None or score>best['score']:
            best=dict(bounds=[x0,y0,x1,y1],score=score,paired=matched,edges=cues,strong=side,minimum=min(required),
                      extent=[W*w,H*h],foot_inferred=bool(gate and t['score']==0))
    if best is None:return dict(deny='inconsistent dimensions')
    l,y,r,t=best['bounds'];yy=slice(y+6,t-6);xx=slice(l+6,r-6)
    good=mask[:,yy,xx]&np.isfinite(dz[:,yy,xx])
    valid=good&(np.abs(dz[:,yy,xx])<.71)
    fraction=valid.mean((1,2));maskok=(ok[:,yy,xx].mean((1,2))>.65)
    p=np.flatnonzero(maskok&best['strong']&(fraction>.32))
    if len(p)>0:
        ed=np.array([a['views'][i]['eye'] for i in p])-np.asarray(a['origin'])
        dirs=ed/length(ed)[:,None];base=np.max(length(dirs[:,None]-dirs[None]))
    else:base=0.
    best.update(positions=p,frame_ids=[a['views'][i]['i']for i in p],baseline=base,
                depth_fraction=fraction,view_valid=maskok,top_visible=int((fraction>.62).sum()))
    return best
def run(label):
    dest=D/'bays'/label;index=load(dest/'index.json')
    need(index['code']==digest(SOURCE/'src/bay_grid4.py'),'unexpected capture code')
    skipped=Counter();total=0;success=0;results={}
    for k,h in index['rows'].items():
        folder=dest/k;src=folder/'coverage.json';m=load(src)
        need(digest(src)==h,'changed crops')
        if not m['choices']:continue
        result={}
        for uid,a in m['choices'].items():
            path=folder/a['file'];need(digest(path)==a['sha'],'changed facade image')
            with np.load(path)as f:res=fit_set(a,dict(f))
            result[uid]=res;total+=1
            if 'deny'in res:skipped[res['deny']]+=1;continue
            if len(res['positions'])>=2:success+=1
            print('%s %s %s %d (%.2f %.2f) top%.2f span%.2f x%.2f box'%(
                k,uid,a['kind'],len(res['positions']),res['minimum'],res['baseline'],res['edges'][2],*res['extent']),res['bounds'],flush=True)
        results[k]=dict(receipt=h,items=result)
    need(total==index['counts']['candidates'],'missing aperture test')
    write(dest/'edges.json',dict(index=digest(dest/'index.json'),code=digest(Path(__file__)),summary=dict(candidates=total,matched=success,skipped=skipped),rows=results))
    print('BAY SIDES',total,success,skipped)
if __name__=='__main__':run(sys.argv[1])
