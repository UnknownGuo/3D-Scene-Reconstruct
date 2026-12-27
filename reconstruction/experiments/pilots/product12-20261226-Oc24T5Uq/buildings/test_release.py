"""Boundary checks plus immutable release and provenance invariants."""
from trials import *
from seat import closure
def fixtures():
    v,f=mesh(mf.Manifold.cube((2.,2.,2.)))
    need(check(v,f)['ok']and not check(v,f[:-1])['ok'],'open-negative')
    # Tiny synthetic perspective fixture exercises the exact connected-patch thresholds.
    # The depth-consistency marks are chosen analytically. No evaluation input is loaded.
    def cross(ncells,nr,nv,cos=.8,depth=3.,angle=True):
        cam={'C':[0.,0.,0.],'R':np.eye(3),'K':[[1,0,.5],[0,1,.5],[0,0,1]]}
        e={'box':[0,0,2,2],'stride':1}
        pick=[]
        for i in range(nv):
            g=(i*.25 if angle else 0.)
            pick.append(dict(orientation=[np.sin(g),0.,np.cos(g)]))
        c=dict(pick=pick,reference=[(e,cam,np.full((2,2),depth),None,None,None)]*nv)
        j=np.arange(nr);xyz=np.repeat((((j//nv)%ncells)*.5+.10)[:,None],3,axis=1)
        return patches([(xyz,np.tile([0.,0.,3.],(nr,1)),j%nv,np.full(nr,cos),np.full(nr,1.),np.zeros(nr,'?'))],c)
    need(cross(3,12,3)['serious']==1 and cross(3,11,3)['serious']==0,'12 rays')
    need(cross(1,16,4)['serious']==1 and cross(1,15,4)['serious']==0,'16 rays')
    need(cross(1,16,3)['serious']==0,'four distinct views')
    need(cross(3,12,3,cos=.18)['confirmed_far_rays']==0,'grazing incidence')
    need(cross(3,12,3,depth=4.)['confirmed_far_rays']==0,'no corroboration')
    need(cross(3,12,3,angle=False)['serious']==0,'no angle')
    need(cross(3,12,3)['max_cells']==3,'diagonal connectivity')
    print('PASS topology, angle, depth, incidence, voxel adjacency and size rules')
def release(compare=None):
    report=load(M/'delivery/report.json')
    summary=load(M/'historical4h/summary.json')['sites']['all']
    need((summary['n'],summary['adopted'])==(258,219),'release roster')
    seen=[];tally=Counter();bad=[]
    for site in SITES:
        stage1=M/'final4h/base'/site;stage2=M/'final4h/lod22'/site
        ver=load(P/'terrain/final4h/out'/site/'ready.json')['sha256']
        for source in [stage1,stage2]:
            index=load(source/'ready.json')
            need(index['terrain_sha']==ver,'terrain')
            need(set(x['id']for x in index['objects'])=={x.stem for x in source.glob('*.npz')},'unexpected mesh')
            if 'terrain_recheck'in index:
                need(sha(index['terrain_recheck'])==index['terrain_recheck_sha'],'ground certificate')
            for x in index['objects']:
                p=source/(x['id']+'.npz')
                need(sha(p)==x['sha256']and sha(M/'product4'/source.parent.name/site/p.name)==x['sha256'],'object hash')
                if compare:
                    a=read(compare/'final4h'/source.parent.name/site/p.name);b=read(p)
                    need(all(np.array_equal(a[k],b[k])for k in ['v','f','groups','evidence','mat','transform']),'geometry or tags')
        live=load(stage2/'ready.json')
        need(live['decision_sha']==sha(stage2/'decisions.json'),'source decisions')
        decisions=load(stage2/'decisions.json')['decisions']
        data=load(M/'release_evidence'/site/'ready.json')
        absolute=load(M/'historical4h'/site/'ready.json')
        for row in absolute['rows']:
            q=load(M/'historical4h'/site/(row['id']+'.json'))
            need(row['valid']==q['fixed']['rays'],'denominator')
            need(row['old_near']-row['lost_near']+row['gained_near']==row['live_near'],'near accounting')
            for key,val in row.items():
                if key in summary['totals']:tally[key]+=val
        need(set(r['id']for r in data['rows']if r['adopted'])=={r['id']for r in live['objects']},'membership')
        for row in decisions:
            seen.append(site+'/'+row['id'])
            if row['replace']:continue
            if not (M/'delivery/retained'/site/(row['id']+'.json')).exists():continue
            r=load(M/'delivery/retained'/site/(row['id']+'.json'))
            need(r['stage1']==r['stage2'] and r['stage2']['roof']['n_bad'] and not r['stage2']['wall']['n_bad'],'retained violations')
            need(r['active_sha256']==r['original_sha256']==sha(stage1/(row['id']+'.npz')),'legacy attribution')
            bad.append(site+'/'+row['id'])
    need(len(seen)==len(set(seen))==258 and tally==summary['totals'],'absolute sums')
    need(len(bad)==7 and set(bad)=={k['key']for k in report['retained_nonplanar']},'legacy violations')
    need(tally['added_vs_original_scene_serious']==tally['added_vs_joint_neighbors_serious']==0,'no new large patch')
    need(not report['worst_new_roof_m']>.001 and not report['worst_new_wall_m']>.001,'1 mm')
    for x in load(M/'final4h/contact/passage.json')['cases']:
        need(x['mesh_components']==1 and len(x['sections'])==15 and all(i['n_post']==3 for i in x['sections']),'posts')
    if compare:
        need(summary==load(compare/'historical4h/summary.json')['sites']['all'],'repeat absolute counts')
        need(report==load(compare/'delivery/report.json'),'repeat statistics')
    print('PASS 329+219 meshes, 258 decisions, original denominators, absolute corpus counts, legacy exceptions, post sections')
if __name__=='__main__':
    fixtures()
    if '--fixture'not in sys.argv:release(Path(sys.argv[2])if '--compare'in sys.argv else None)
