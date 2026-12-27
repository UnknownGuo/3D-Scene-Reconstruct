"""Check a fitted bright band against the high part of each independent primary depth profile.
A direct MVS median mixes the two wall faces and the very thin top. Retain it for comparison.
Require multiple cameras to contain actual high points within the fitted band at many stations.
"""
from perimeter_fit4 import *
def crest_support(r,s,cfg,pack):
    raw=pack['points'];v=raw[:,3].astype(int);L=r['length']
    x=raw[:,0];d=raw[:,1]-s['offset']-s['slope']*(x-L/2);w=s['width'];h=s['rise']
    z=raw[:,2]
    bins=max(9,int(L/.235));N=len(pack['eye'])
    b=np.floor(x*bins/L).astype(int);inside=(b>=0)&(b<bins)
    keep=(d>=-.05)&(d<=w+.05)&inside
    backing=(d>=w+.42)&(d<=w+1.18)&inside
    exterior=(d<-.24)&(d>-.63)&inside
    levels=np.full((N,bins,4),np.nan)
    for jj,mask in enumerate([keep,backing,exterior]):
        ids=np.flatnonzero(mask)
        if not len(ids):continue
        code=v[ids]*bins+b[ids];order=np.argsort(code)
        for group in np.split(ids[order],np.where(np.diff(code[order]))[0]+1):
            if len(group)<3:continue
            i=group[0];val=np.sort(z[group])
            levels[v[i],b[i],jj]=val[int(.80*(len(val)-1))]if jj==0 else val[len(val)//2]
            if jj==0:levels[v[i],b[i],3]=np.mean(abs(val-h)<.145)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        crest,inside_h,outside,seen=np.nanmedian(levels,axis=0).T
        med=np.nanmedian(crest);spread=np.nanmedian(abs(crest-med))
        delta=np.nanmedian(crest-inside_h)
        window=np.clip(.085+.16*h,.105,.182)
        m=(abs(levels[:,:,0]-h)<=window)&(levels[:,:,3]>.20)
        good=((m.sum(0)>=2)&(abs(crest-h)<=window)&(crest>.09)&((crest-inside_h)>.103)&
              (~np.isfinite(outside)|(crest>outside-.044)))
        counts=m.sum(1)
        witnesses=np.flatnonzero(counts>=max(3,round(bins*.22)))
    def number(x):return float(x)if np.isfinite(x)else -9.
    result=dict(top=number(med),mad=number(spread),delta=number(delta),frame_positions=witnesses,
                observed=good.astype(int),stations=bins,coverage=float(good.mean()),support=m.sum(0),
                profile=np.round(np.nan_to_num(np.stack([crest,inside_h,outside]).T,nan=-9.),4))
    grid=np.array(s['support_x'])
    v,rawg,visible=albedo(pack)
    # Each quantity is recomputed from its own source. Do not substitute the median fit vote here.
    current=dict(s);x,markers=robust(current,r,cfg,pack,v,rawg,visible)
    need(np.allclose(x,grid,atol=5.1e-5)and current['positions'].tolist()==s['positions'],'photometric lineage')
    # Fill at most a single isolated missing station when both ends agree.
    high=good.copy()
    high[1:-1]|=good[2:]&good[:-2]
    cap=high[(grid*bins/L).astype(int).clip(0,bins-1)]&(np.convolve(markers.astype(float),np.ones(7)/7,mode='same')>=.41)
    diff=np.diff(np.r_[1,cap.astype(int),1])
    for i,j in zip(np.flatnonzero(diff==-1),np.flatnonzero(diff==1)):
        if i>0 and j<len(x) and x[j]-x[i-1]<.225:cap[i:j]=True
    result['spans']=[[x[i],x[j-1]]for i,j in intervals(cap)]
    result['longest']=max((j-i for i,j in result['spans']),default=0.)
    return result
def review(label,fit):
    d=D/'perimeter'/label;book=load(d/(fit+'_index.json'));code=digest(Path(__file__))
    need(book['code']==digest(SOURCE/'src/perimeter_fit4.py')and book['src']==digest(d/'strips_index.json'),'unregistered fit')
    entries={};est=0;trials=0
    for k,h in book['rows'].items():
        f=d/k;t=f/(fit+'.json');need(h==digest(t),'missing measurement')
        obj=load(t);cur=load(f/'strips.json')
        need(obj['manifest']==digest(f/'strips.json')and cur['source']==digest(f/'scan.json'),'detached strip')
        rails=load(f/'scan.json')['rows'];results=[]
        for r,cfg in zip(obj['rails'],cur['records']):
            trials+=1;seq=cfg['seq'];rod=rails[seq]
            if 'skip'in r or len(r['positions'])<3 or r['quality']<.16 or r['paired_fraction']<.23:
                results.append(dict(sequence=seq,skip='insufficient continuous paired edges'));continue
            need(digest(f/cfg['file'])==cfg['sha']==r['strip'],'strip mismatch')
            with np.load(f/cfg['file'])as a:d0=dict(a)
            cert=crest_support(rod,r,cfg,d0)
            cert['sequence']=seq;est+=1
            results.append(cert)
            print(('*'if not obj['prior']else ' ')+k,'#%02d'%seq,'h%.2f/%.2f/%.2f Δ%.2f mad%.2f D%d/%d C%.2f L%.2f/%.2f'%(r['rise'],r['top'],cert['top'],
                cert['delta'],cert['mad'],len(cert['frame_positions']),len(r['positions']),cert['coverage'],cert['longest'],rod['length']),flush=True)
        entries[k]=dict(measurements=h,profiles=results)
    write(d/'crowns.json',dict(fit=fit,code=code,source=digest(d/(fit+'_index.json')),rows=entries,eligible=est,all=trials))
    print('CRESTS',est,trials)
if __name__=='__main__':review(*sys.argv[1:3])
