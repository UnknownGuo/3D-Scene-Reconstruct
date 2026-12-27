"""Show where the measured heights and the out-of-fold step disagree. No inpainting."""
from foundation import *
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Polygon as Patch
def inspect(site,k):
    d=ROOT/'batch'/site/'objects'/k
    a=np.load(d/'adaptive/oof.npz');t=load(d/'adjacent.json')
    U=a['U'];z=a['proposed'];n=int(np.load(d/'samples.npz')['N'])
    base=load(d/'case.json')
    need(t['allowed'] and t['step_trial']['used'] and not t['em'] and t['method']=='terrace','unverified step')
    info=t['diagnostics'];P=sh.from_geojson(t['seam']['polygon']);L=sh.from_geojson(info['low_polygon'])
    ends=np.array(info['endpoints'])
    low=(np.arange(len(U))>=n)
    wrong=abs(z-U[:,2])>3
    lower_ok=abs(z[low]-U[low,2])<=.30
    midpoint=(info['height']+info['upper_height'])*.5
    need(np.array_equal(U[:,2]<midpoint,low)and np.array_equal((z<midpoint)!=low,wrong),'band classification mismatch')
    need(wrong.sum()==info['wrong'] and all(r['diagnostics']['endpoints']==info['endpoints']for r in t['folds']),'unaligned step line')
    lo_total=int(low.sum());old=np.abs(a['coarse']-U[:,2]);err=np.abs(z-U[:,2])
    ledger=dict(site=site,id=k,n=len(U),low=lo_total,upper=n,area=info['area_m2'],lower_height=info['height'],upper_height=info['upper_height'],
        accepted=int(lower_ok.sum()),frozen_accepted=int((old[low]<=.30).sum()),miss_low=int((low&wrong).sum()),miss_high=int((~low&wrong).sum()),lower_p90=np.quantile(err[low],.9),
        old=t['original']['p90'],single=t['single_model']['p90'],new=t['proposed']['p90'],foundation=info['foundation']['ground_support_m2'],
        raw_bound=base['roof'],bound=t['seam']['polygon'],inferred=info['low_polygon'],uncertainty='Opposite height band in three-fold comparison, absolute difference > 3 m. Not ground truth. No samples dropped.')
    mark=ROOT/'checks'/'terrace_geometry';mark.mkdir(exist_ok=True,parents=True)
    prefix=site+'-'+k
    save(mark/(prefix+'.json'),ledger)
    np.savez_compressed(mark/(prefix+'.npz'),U=U,predicted=z,fold=a['fold'],low=low,conflict=wrong,absolute_error=err)
    plt=Figure(figsize=(10.4,4.0),dpi=170,layout='constrained');FigureCanvasAgg(plt);plan,profile=plt.subplots(1,2,gridspec_kw=dict(width_ratios=[1,1.36]))
    ink='#18394d';blue='#008779';light='#81a0b4';warn='#ba284c';ochre='#eaa93c'
    p0=ends.mean(0);delta=ends[1]-ends[0];axis=delta/np.linalg.norm(delta);normal=np.array([-axis[1],axis[0]])
    normal*=np.sign((U[low,:2]-p0).mean(0)@normal)
    t0=(U[:,:2]-p0)@normal;along=(U[:,:2]-p0)@axis
    show=(np.abs(along)<np.linalg.norm(delta)*.52)&(np.abs(t0)<3.0)
    bbox=sh.get_coordinates(L)-p0;lo=bbox.min(0)-.75;hi=bbox.max(0)+.75
    plan.add_patch(Patch(bbox,closed=True,color='#f8dfb2',alpha=.49,lw=0))
    plan.plot(*(sh.get_coordinates(P)-p0).T,lw=1.25,color=ink)
    plan.plot(*(ends-p0).T,lw=1.4,color='#ae7231',ls='--')
    for ix,col in [(low,blue),(~low,light)]:
        plan.scatter(*(U[ix,:2]-p0).T,s=9,c=col,zorder=3)
        sel=ix&show
        profile.scatter(t0[sel],U[sel,2],c=col,s=10,zorder=3)
    plan.scatter(*(U[wrong,:2]-p0).T,marker='x',s=25,lw=1.15,c=warn,zorder=5)
    bad=show&wrong
    profile.scatter(t0[bad],U[bad,2],marker='x',s=28,lw=1.2,c=warn,zorder=5)
    a0,b0=info['lower_height']if 'lower_height'in info else info['height'],info['upper_height']
    profile.plot([-3,0,0,3],[b0,b0,a0,a0],ls='--',lw=1.6,color='#ae7231')
    plan.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='X (m)',ylabel='Y (m)')
    plan.set_aspect('equal')
    profile.set(xlim=(-3.05,3.05),ylim=(a0-.6,b0+1.85),xlabel='Signed distance to step (m)',ylabel='Height (m)')
    plan.set_title(k+'   /   XY',loc='left',color=ink,weight='bold')
    profile.set_title('Upper %.2f m    /    Lower %.2f m'%(b0,a0),loc='left',color=ink,weight='bold')
    for ax in (plan,profile):
        ax.set_axisbelow(True);ax.grid(ls='-',color='#dce8ea',lw=.5)
        ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.tick_params(colors='#486275',labelsize=9,length=0,pad=4)
    outfile=prefix+'-heights.png';plt.savefig(ROOT/'docs/assets'/outfile,bbox_inches='tight',dpi=170);plt.clear()
    return dict(**ledger,fig='assets/'+outfile)
def build():
    out=[]
    for s in load(ROOT/'result.json')['scenes']:
        for k,r in load(ROOT/'batch'/s/'adaptive.json').items():
            if r.get('step_trial',{}).get('used'):out.append(inspect(s,k))
    return out
