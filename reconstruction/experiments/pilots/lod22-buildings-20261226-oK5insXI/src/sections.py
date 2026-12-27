"""Paired orthogonal sections of actual Blender readbacks and fixed development points."""
from foundation import *
from pixelcheck import set_models
from rhythm import local,back
def sections(c,R,A,models):
    T=R['T']; w,h=T['extent'];U=A['U']
    cuts=list(R.get('cuts',[]))
    if R['kind']=='parallel':
        cuts=[(1,float(np.mean(R['columns'][1]))),(0,float(R['troughs'][-3]+R['period']*.61)),(1,float(np.mean(R['columns'][-1])))]
    P=sh.from_geojson(c['roof'])
    result=[]
    for i,(axis,pos) in enumerate(cuts):
        a=np.arange(.005,T['extent'][axis],.018);x=np.empty((len(a),2));x[:,axis]=a;x[:,1-axis]=pos
        xy=back(T,x);m=sh.contains_xy(P.buffer(-.002),*xy.T)
        u=local(T,U);b=np.abs(u[:,1-axis]-pos)<.20
        lines={}
        for name,(v,f,_,_)in models.items():
            t=v[f];zz=roofs_at(t,xy)
            zz[~m]=np.nan
            lines[name]=zz
        result.append(dict(axis=axis,pos=pos,sample=a,lines=lines,X=u[b,axis],Z=U[b,2],inside=m))
    return result
def draw(c,R,A,dest):
    models=set_models(c);plt=open_fig()
    models.pop('boundary',None)
    data=sections(c,R,A,models)
    label={'coarse':'Baseline','main':'Main roof','enabled':'With hypotheses','facets':'Historic facets'}
    styles={'coarse':('#a75b32',1.35,'--'),'main':('#006461',1.6,'-'),'enabled':('#e99a24',1.3,'-'),'facets':('#9c97b5',.85,'-')}
    fig,axes=plt.subplots(len(data),1,figsize=(13.5,2.85*len(data)),squeeze=False)
    saved={};quality=[]
    for i,row in enumerate(data):
        ax=axes[i,0];xx,zz=row['X'],row['Z']
        ax.set_facecolor('#f5f8fa')
        ax.scatter(xx,zz,s=5,color='#455976',alpha=.45,zorder=2,lw=0,label='MVS / ±0.20 m')
        for name,z in row['lines'].items():
            if name=='enabled' and not np.any(abs(z-row['lines']['main'])>.04):continue
            color,w,lin=styles[name]
            ax.plot(row['sample'],z,lw=w,color=color,ls=lin,zorder=4 if name=='main' else 3,label=label[name])
            saved[f'{i}_{name}']=z
        q=row['axis'];name='U' if q==0 else 'V'
        ax.set_title(f"{chr(65+i)}    {name} axis    /    {('V' if q==0 else 'U')} = {row['pos']:.2f} m    /    {len(xx):,} points",loc='left',fontsize=11,pad=9)
        ax.set_ylabel('Z  (m)');ax.set_xlabel('Position  (m)',loc='right')
        ax.set_xlim(0,row['sample'][-1]);ax.grid(alpha=.22);ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.legend(frameon=False,ncol=5,loc='upper right',bbox_to_anchor=(1,.99+(.36 if i<len(data) else .1)),fontsize=9)
        saved.update({f'{i}_X':xx,f'{i}_Z':zz,f'{i}_sample':row['sample']})
        main=row['lines']['main'];keep=row['inside']
        quality.append(dict(axis=name,pos=row['pos'],n_depth=len(xx),n_profile=int(keep.sum()),n_hits=int(np.isfinite(main[keep]).sum()),span_m=np.nanmax(main)-np.nanmin(main)))
    fig.tight_layout(h_pad=1.2);fig.savefig(dest,dpi=135,bbox_inches='tight',pad_inches=.2);plt.close(fig)
    save('cuts.json',quality);np.savez_compressed('cuts.npz',**saved)
if __name__=='__main__':
    c,j,A=runtime();draw(c,load('fit.json'),A,'sections.png')
