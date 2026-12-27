"""Conservative geometric promotion, not an independent accuracy evaluation."""
from evidence import d5 as arch, D,Path,np,json,Counter

def run(proposals_dir='plans',approved_dir='approved',stat_name='fit.json'):
    if any(Path(item).name!=item for item in (proposals_dir,approved_dir,stat_name)):raise ValueError('workdir only')
    target=D/approved_dir;target.mkdir(exist_ok=False);aggregate=[];live=[];count=Counter()
    for path in sorted((D/proposals_dir).glob('*.json')):
        site=path.stem;plan=arch.load(path);plan['withheld']=[];proposals=plan['extras'];plan['extras']=[]
        if proposals:
            cs,obs=arch.reopen(site,Path('arch/samples'));buildings={b.id:b for b in arch.buildings(site)}
        for it in proposals:
            count['candidate']+=1
            ev=it['evidence'];b=buildings[it['parent']];g=next(g for g in b.groups if g.role=='wall' and g.key==ev['group']);p,ii,data=obs(b,g)
            i,j=[ii.index(v['seq'])for v in ev['views']];l,y,r,t=ev['box'];sel=(p.x>=l)&(p.x<r)&(p.y>=y)&(p.y<t);xyz=p.xyz[sel];delta=data['dz'][[i,j]][:,sel]
            rays=[arch.unit(cs[ii[k]]['C']-xyz)for k in [i,j]];common=(abs(delta)<.51).all(0)&((rays[0]*rays[1]).sum(1)<=np.cos(np.radians(8)))
            assert int(common.sum())==ev['shared_samples']
            samples=np.stack([(arch.unproject_hit(cs[ii[k]],xyz[common],dz[common])-xyz[common])@g.n for k,dz in zip((i,j),delta)])
            aggregate.append(samples.ravel());mids=np.median(samples,axis=1)
            # Smaller of the two independently fitted L1 offsets. No excavation,
            # and never extend beyond the original D5 attachment envelope.
            relief=float(min(ev['standard_relief_m'],mids.min()))
            prior=np.abs(samples);candidate=np.abs(samples-.035)
            before=np.percentile(prior,[50,90]);constant=np.percentile(candidate,[50,90])
            if constant[0]>before[0]:count['constant_worse_median']+=1
            info=dict(normal_median=mids.tolist(),before=before.tolist(),standard=constant.tolist(),relief=relief)
            if relief<=0:reason='depth_behind_wall_or_conflicting'
            else:
                fitted=abs(samples-relief);diff=np.percentile(fitted,[50,90])-before;mae=(fitted-prior).mean(1)
                info.update(p50_delta=float(diff[0]),p90_delta=float(diff[1]),mae_delta=mae.tolist())
                reason='worse_distribution' if max(*diff,*mae)>0 else None
            if reason:
                count['withheld']+=1;count[reason]+=1
                plan['withheld'].append(dict(id=it['id'],parent=it['parent'],reason=reason,fit=info));continue
            ev['fit']=info;ev['proposal_relief_m']=ev.pop('standard_relief_m');ev['fitted_relief_m']=relief
            v=np.array(it['v']);v[4:]=v[:4]+relief*g.n;it['v']=v.tolist();plan['extras'].append(it)
            count['accepted']+=1;live.append(np.stack([prior.ravel(),fitted.ravel()]))
        (target/path.name).write_text(json.dumps(plan,ensure_ascii=False,indent=1,sort_keys=True,allow_nan=False)+'\n')
    a=np.concatenate(aggregate);stat=dict(count,sample_view_pairs=len(a),old_p50_p90=np.percentile(abs(a),[50,90]).tolist(),standard_p50_p90=np.percentile(abs(a-.035),[50,90]).tolist())
    if live:stat['accepted_before_after']=np.percentile(np.concatenate(live,axis=1),[50,90],axis=1).T.tolist()
    (D/stat_name).write_text(json.dumps(stat,indent=1))
    return stat
