"""Diagnostics, independent of model selection. Only the 46 modeling exposures."""
from plots import *
def alignment():
    d=W/'survey/karlsruhe100/v1';q=load(d/'alignment.json');idx={r['name']:r for r in load(d/'source.json')['files']}
    records=[];groups={}
    for r in q['delta']:
        c=idx[r['frame']];key=c['flight_group'];u=dict(group=key,xy=[c['x'],c['y']],dy=r['err_m'][1],err=r['err_m'],reserved_geo=r['excluded_from_fit'])
        groups.setdefault(key,[]).append(u);records.append(u)
    fig,axes=plt.subplots(1,2,figsize=(10,3.65),layout='constrained')
    for j,(leg,g) in enumerate(sorted(groups.items())):
        p=np.array([u['xy'] for u in g]);z=np.array([u['dy']for u in g]);color='#266880' if p[0,1]>p[-1,1]else '#ce5e37'
        axes[0].plot(p[:,0],p[:,1],color=color,lw=1)
        axes[1].plot(np.arange(1,len(g)+1),z,color=color,lw=1.4,alpha=.80)
        for i,v in enumerate(g):
            for ax,x,y in [(axes[0],p[i,0],p[i,1]),(axes[1],i+1,z[i])]:
                ax.scatter(x,y,s=27 if v['reserved_geo']else 9,edgecolors=color,facecolors='white' if v['reserved_geo']else color,zorder=3)
    for ax in axes:
        ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    axes[0].set(xlabel='Local east (m)',ylabel='Local north (m)',title='46 modeling views   /   GNSS')
    axes[1].axhline(0,color='grey',ls='--',lw=.7)
    axes[1].set(xlabel='Exposure index within sampled leg',ylabel='North residual (m)',title='Aligned SfM minus GNSS')
    fig.savefig(D/'gps.png',dpi=150);plt.close(fig)
    report=dict(legs=len(groups),toward=sum(np.sign(g[-1]['dy']-g[0]['dy'])==np.sign(g[-1]['xy'][1]-g[0]['xy'][1])for g in groups.values()),residuals=q['residuals'],details=records)
    print(report['legs'],report['toward']);save(O/'gps.json',report)
def step():
    p=O/'fit/plymouth/B014/linked';m=W/'meta/regions/plymouth/B014'
    a=np.load(p/'oof.npz');U=a['U'];E=abs(a['reference']-U[:,2]);N=abs(a['pred']-U[:,2])
    out={}
    with np.load(m/'index.npz')as ar:
        for k in ar:
            ix=ar[k];x,y=E[ix],N[ix];out[k]=dict(n=len(x),p0=np.percentile(x,90),p1=np.percentile(y,90),bad0=int((x>.3).sum()),bad1=int((y>.3).sum()),added=int(((x<=.3)&(y>.3)).sum()),regained=int(((x>.3)&(y<=.3)).sum()))
    print(out['original'],out['low']);save(O/'step.json',out)
    for k in ['B045','B046']:
        t=load(O/'fit/industrial'/k/'linked/fit.json')['training'][-1]['attachments']
        print(k,len(t),sum(len(q['crossed_labels'])>1 for q in t.values()),sum(q['n']==0 for q in t.values()))
if __name__=='__main__':alignment();step()
