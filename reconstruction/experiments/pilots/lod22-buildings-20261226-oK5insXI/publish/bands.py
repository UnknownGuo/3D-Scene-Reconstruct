"""Reconcile upper/lower fixed-grid residuals. All rows remain in scoring, including lower clutter."""
from foundation import *
def stats_pair(U,pred,old):
    if len(U)==0:return dict(n=0,p90=None,old=None)
    return dict(n=len(U),p90=np.quantile(abs(pred-U[:,2]),.9),old=np.quantile(abs(old-U[:,2]),.9))
def run():
    result=load(ROOT/'result.json');summary={};all_sites={}
    for site,rec in result['scenes'].items():
        d=ROOT/'batch'/site
        inv=load(d/'inventory.json');tr=load(d/'transfer.json');detail={}
        for k,c in inv.items():
            if c['category']!='building':continue
            p=d/'objects'/k
            m=tr[k];samples=np.load(p/'samples.npz');res=np.load(p/'oof.npz')
            U=res['U'];n=int(samples['N']);pred=res['z'];old=res['old']
            need(0<=n<=len(U)==c['n']==m['main']['n'] and np.array_equal(U,samples['U']),'sample drift')
            need(np.array_equal(res['fold'],samples['fold'])and np.array_equal(fold(U),res['fold']),'different splits')
            need(np.all(U[n:,2]<=c['z0']-1.85+.00001),'lower band')
            all0=stats_pair(U,pred,old)
            need(np.isclose(all0['p90'],m['main']['p90'],rtol=0,atol=1e-9)and np.isclose(all0['old'],m['old']['p90'],rtol=0,atol=1e-9),'fixed P90')
            hi=stats_pair(U[:n],pred[:n],old[:n]);lo=stats_pair(U[n:],pred[n:],old[n:])
            need(hi['n']+lo['n']==all0['n'],'missing support')
            detail[k]=dict(full=all0,upper=hi,lower=lo,clipped=c['clipped'],registered=c['registered'],
                  far_below=int((U[:,2]<c['z0']-5).sum()),frozen_height=c['z0'],reference_area=c['area'],
                  count_raster_ratio=c['covered'],levels=len(m.get('roof_band',[])))
        need(len(detail)==rec['tested'],'missing roofs')
        summary[site]=dict(n=len(detail),clipped=sum(v['clipped']for v in detail.values()),tiers=sum(v['levels']>1 for v in detail.values()),
                  total=sum(v['full']['n']for v in detail.values()),upper=sum(v['upper']['n']for v in detail.values()),
                  lower=sum(v['lower']['n']for v in detail.values()),far_below=sum(v['far_below']for v in detail.values()),
                  upper_still_over=sum(v['upper']['p90']is not None and v['upper']['p90']>.30 for v in detail.values()))
        all_sites[site]=detail
        print('BANDS',site,summary[site])
    need(sum(v['total']for v in summary.values())==result['bins'],'whole denominator')
    save(ROOT/'checks/bands.json',dict(summary=summary,sites=all_sites,
         scope='Upper and lower fixed sample groups for diagnosis only. Lower cells are at least 1.85 m below the frozen roof reference. Neither group denotes certified roof points. Main results retain every bin.'))
if __name__=='__main__':run()
