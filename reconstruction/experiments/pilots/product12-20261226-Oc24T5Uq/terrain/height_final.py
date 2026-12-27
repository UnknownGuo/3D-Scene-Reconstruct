"""Fixed-domain post-assembly controls and a second independent interpolation method."""
from holdout import population,mask,metric,G,M as hold_methods,predict
from sampler import Terrain
from sources import *
from dataclasses import replace
import sys,time
variant=os.environ.get('TERRAIN_FINAL','border4g')
assert variant in ('border4g','final4h')
base=QA/('final_height' if variant=='border4g' else 'final_height4h')
base.mkdir(exist_ok=True)
def exterior(site):
    full=Terrain(site,O/variant/'out');old=Terrain(site)
    ix,iy=np.rint((old.origin-full.origin)/full.step).astype('i')
    assert full.step==old.step==.5
    X=full.z[iy:iy+old.shape[0],ix:ix+old.shape[1]]
    prior=Terrain(site,O/'v4g/out')
    if variant=='border4g':assert np.array_equal(X,prior.z)
    else:
        lock=load(O/'final4h/qa/manifest.json')[site]
        assert full.version==lock['sha256']
        change=(X!=prior.z).any(-1)
        assert .25*change.sum()==lock['dry_original_changed_m2']
        assert not np.any(change&((prior.ev==0)|(prior.group==3)|(prior.mat==MAT.index('water'))))
    return full,old,X
def laplace(X,hidden):
    # Only incidences of cells outside the hole and 1-cell guard enter; the
    # hidden heights themselves have no influence on preconditioner or stopping.
    H,W=hidden.shape
    summed=np.zeros((H+1,W+1),'f8');count=np.zeros(summed.shape,'u1')
    for k,(r,c) in enumerate([(0,0),(0,1),(1,1),(1,0)]):
        region=np.s_[r:H+r,c:W+c]
        summed[region]+=np.where(hidden,0.,X[...,k]);count[region]+=~hidden
    u=count==0;known=~u
    summed[known]/=count[known]
    # Neumann exterior at a stripe crossing the original boundary. No outside padding controls.
    y,x=np.where(u);off=y*(W+1)+x
    near=nd.distance_transform_edt(u,return_distances=False,return_indices=True)
    values=summed.ravel()
    values[off]=summed[near[0,y,x],near[1,y,x]]
    del near
    left=off-(x>0);right=off+(x<W);down=off-(y>0)*(W+1);up=off+(y<H)*(W+1)
    residual=0.
    for i in range(600):
        tmp=.25*(values[left]+values[right]+values[down]+values[up])
        residual=float(np.max(abs(tmp-values[off]),initial=0.))
        values[off]=tmp
        if residual<.00005:break
    assert residual<.0001
    return .5*(summed[:-1,:-1]+summed[1:,1:]),dict(free_vertices=len(y),iterations=i+1,residual_m=residual)
def measure(site):
    start=time.monotonic();full,old,X=exterior(site);a=scene(site);raw,good,ref=population(site,a)
    source=QA/'height'/(site+'.npz');baseline=np.load(source)['samples']
    changed=(old.z!=X).any(-1);height=.5*(X[...,0]+X[...,2]);near=nd.maximum_filter(changed,size=15)
    # Only edited outside cells become additional controls. Never use the final Z
    # in the withheld dry region or its guard. Same solver and same original truth.
    replacement=replace(a,z=np.where(changed,height,a.z),observed=a.observed&~changed,
        unstable=a.unstable&~changed,src=np.where(changed,2,a.src).astype('u1'),cap=np.where(changed,np.nan,a.cap))
    if a.ray_cap is not None:replacement=replace(replacement,ray_cap=np.where(changed,np.inf,a.ray_cap))
    pred=np.zeros(len(baseline),'f');harm=pred.copy();actual=pred.copy();flag=np.zeros(len(baseline),bool)
    logs={}
    for i,key in enumerate(hold_methods):
        h,guard=mask(a,key);r,c=np.where(h&raw);q=baseline['method']==i
        assert np.array_equal(r,baseline['r'][q])and np.array_equal(c,baseline['c'][q])
        assert np.array_equal(good[r,c],baseline['clean'][q])and np.array_equal(a.z[r,c],baseline['reference_m'][q])
        pred[q]=predict(replacement,guard,good,False)[r,c]
        out,records=laplace(X,guard&~np.isfinite(a.level))
        harm[q]=out[r,c];actual[q]=height[r,c];flag[q]=near[r,c]
        logs[key]=dict(held=len(r),guard_cells=int(guard.sum()),edited_in_guard=int((changed&guard).sum()),edited_controls_outside=int((changed&~guard).sum()),harmonic=records)
        print(site,key,records,'elapsed',round(time.monotonic()-start,1),flush=True)
    p=base/(site+'.npz')
    np.savez_compressed(p,conditioned_m=pred,harmonic_m=harm,locked_m=actual,within_3p5m_edited=flag)
    dump(base/(site+'.json'),dict(terrain=full.version,source=sha(source),sample_sha=sha(p),methods=logs,edited_cells=changed.sum(),note='No added border cells in any original denominator. Frozen-context reinterpolation only; not independent data.'))
def summary():
    rows={};pool=[]
    for site in os.environ['SITES'].split():
        f=np.load(QA/'height'/(site+'.npz'))['samples']
        x=np.load(base/(site+'.npz'))
        r=np.rec.fromarrays([f['method'],f['cls'],f['clean'],f['reference_m'],f['held_m'],x['conditioned_m'],x['harmonic_m'],x['locked_m'],x['within_3p5m_edited']],names='method,cls,clean,ref,initial,conditioned,harmonic,locked,near')
        rows[site]=r;pool.append(r)
    rows['pooled']=np.concatenate(pool).view(np.recarray)
    out={};comparison=[]
    for site,r in rows.items():
        out[site]={}
        for k,label in G.items():
            o=out[site][label]={}
            for key,sel in {'profile':r.method<2,'hole':r.method>=2,'all':r.method>=0}.items():
                o[key]=j={}
                for h,flag in {'raw':sel,'clean':sel&r.clean,'clean_near_edits':sel&r.clean&r.near}.items():
                    d=r[flag&(r.cls==k)]
                    j[h]={n:metric(d[n]-d.ref) for n in ['initial','conditioned','harmonic','locked']}
                if k==2 and key!='all':
                    q=j['clean'];comparison.append(dict(site=site,group=key,n=q['initial']['n'],
                        initial=q['initial']['p90_m'],final_constraints=q['conditioned']['p90_m'],harmonic=q['harmonic']['p90_m'],
                        conditioned_pass=q['conditioned']['under_25_30cm'],harmonic_pass=q['harmonic']['under_25_30cm']))
        print(site,[(w['group'],w['n'],round(float(w['initial']),4),round(float(w['final_constraints']),4),round(float(w['harmonic']),4))for w in comparison if w['site']==site])
    dump(base/'summary.json',out);dump(base/'hard.json',comparison)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='summary':summary()
        else:measure(s)
