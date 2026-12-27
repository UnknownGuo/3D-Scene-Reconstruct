from core import *
import math,hashlib

def details(source,q):
    out=dict(code=sha(__file__),claim_checks=0,split_hits=0,visibility={},extremes=[],per_station=[],glint=sha('audit/glint5.json'));data={};labels={};classes={};planes={};rec={}
    for site in sites:
        home=Path('assembled_d5',site);r=home/'rt';doc=load(r/'manifest.json');sidx=np.load(r/'topology/split_membership.npz');meta=load(Path('control7',site,'cold.json'));req(meta['native']==sha(r/'scene.xml') and meta['reference']==sha(home/'welded/rt/scene.xml') and meta['map']==sha(r/'topology/split_membership.npz') and meta['adapter']==sha('src/rf.py') and meta['version']=='2.2.0','unknown config');lookup={v['name']:v for v in load(home/'eaves/plan.json')['edges']if 'probe'in v};req(len(lookup)==q['sites'][site]['n'],'edges');labels[site]={o['id']:o['material']for o in doc['objects']};classes[site]={o['id']:o['material']for o in load(home/'welded/rt/manifest.json')['objects']};planes[site]={name[:-5]:sidx[name] for name in sidx.files if name.endswith('_face')};sel=planes[site]
        for name,t in lookup.items():
            p=Path('control7',site,name+'.json');d=load(p);data[site,name]=d['trials'];item=t['probe'];req(item==d['probe'] and item['test']=='diffraction'and d['binding']==sha(Path('control7',site,'cold.json')),'plan');key=t['object'];valid=set([item['primitive'],item['wall_primitive']]);children=set(doc['entities'][key]['children']);req(children==set(doc['split_entities'][key]['shape_ids']),'mismatched family');station=dict(site=site,name=name,sha=sha(p),serial=d['serial'],trials=d['trials'],probe=item);out['per_station'].append(station)
            for seed in ['42','73']:
                for arm in ['parent','split','joined']:
                    a=d['trials'][seed][arm];best=a.get('best');out['claim_checks']+=1;matched=False
                    if best is not None:
                        req(best['type_code']==8 and math.isfinite(best['gain_db'])and math.isfinite(best['delay_ns']),'unverified path');f=best['primitive'];child=best['id'];req(child in children if arm=='split' else child==key,'foreign entity')
                        if arm=='split':
                            req(0<=f<len(sel[child]),'bad face');f=int(sel[child][f]);
                            if a['pass_physics']:req(best['parent_primitive']==f,'child mapping');out['split_hits']+=1
                        target=np.asarray(item['target']);dist=float(np.linalg.norm(target-np.asarray(best['point'])));length=float(np.linalg.norm(target-item['tx'])+np.linalg.norm(target-item['rx']));delta=abs(length-best['delay_ns']*.299792458);req(abs(dist-best['distance_to_target_m'])<1.e-8 and abs(delta-best['length_error_m'])<1.e-8,'recorded residual');matched=f in valid and dist<.02 and delta<.02
                    req(matched==a['pass_physics'],'verdict contradicts best path '+site+'/'+name)
    for arm in ['split','joined']:
        for metric in ['gain','delay']:
            for side,func in [('min',min),('max',max)]:
                rows=[]
                for seed in ['42','73']:
                    first=func((v for v in q['events'] if v[seed][arm]['paired']),key=lambda v:v[seed][arm][metric]);rows.append((first['site'],first['name'],first[seed][arm][metric]))
                a,b=rows;req(a[2]==b[2],'different bounds');s,n,dev=a;stats=data[s,n];key=stats['42']['parent']['best']['id'];pair=stats['42'][arm]['best'];ref=stats['42']['parent']['best'];same=a==b and all(stats['42'][mode]['best']==stats['73'][mode]['best'] for mode in [arm,'parent']);req(same,'different targets');child=pair['id'] if arm=='split' else next(k for k,m in planes[s].items() if k.startswith(key+'__')and pair['primitive']in m);mat=labels[s][child];coefs=None
                if arm=='joined':
                    table=np.load(Path('bridge_5b',s,'tables',key+'.npy'));coefs=table[pair['primitive']].tolist();coeff=source['params'][mat];req(np.array_equal(table[pair['primitive'],:2],np.asarray([coeff['er'],coeff['sigma']],dtype='f4')),'table vs material')
                out['extremes'].append(dict(arm=arm,metric=metric,side=side,site=s,name=n,delta=dev,similar_best=same,ref_material=classes[s][key],material=mat,table=coefs,counts=[stats[k][arm]['paths']for k in ('42','73')],target=ref['primitive'],parent=pair.get('parent_primitive',pair['primitive'])))
    for k,v in q['views'].items():
        s=v['site'];t=Path('ground_d/out',s,'Terrain.npz');p=Path('audit/visible7all',k+'.npz');req(sha(p)==v['map']and sha(t)==v['surface'],'stale');z=np.load(t);tri=z['v'][z['f']].astype('f8');a=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);water=load(Path('assembled_d5',s,'rt/manifest.json'))['material_names'].index('water');req(water==6 and (a[:,2]>=0).all() and (np.linalg.norm(a,axis=1)>0).all(),'orientation or water ID');g=np.load(p);x,y=g['x'][:-1,:],g['y'][:,:-1];both=(x>0)&(y>0);same=np.load(Path('audit/visible7',k+'.npz'));req(all(np.array_equal(g[t],same[t])for t in ('x','y')),'mismatched xy');out['visibility'][k]=dict(water=water,vertical=int((a[:,2]==0).sum()),coincide=int(both.sum()),disagree=int((both&(x!=y)).sum()),x=int(np.count_nonzero(g['x'])),y=int(np.count_nonzero(g['y'])),shape=sha(p))
    g=load('audit/glint5.json');c=next(t for t in source['cards'] if t['id']=='clerestory');req(g==source['glint'] and g['pose']==c['pose_hash'] and g['image']==c['sha']['after'] and g['blend']==sha('assembled_d5/industrial/model.blend')and g['script']==sha('review/glint5.py')and len(np.load('audit/glint5-pixels.npy'))==g['rays']==5813 and g['hits']=={'B050/roof_metal':5813},'unbound clerestory');return out
