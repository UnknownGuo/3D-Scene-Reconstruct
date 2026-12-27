"""Conservative upright reservoir evidence across deck context, side photos and cross sections."""
from circular4 import TANK,check as request_missing
from machinery4 import *
def inspect(k,t,a,v):
    def cols(field):
        return sorted({int(t['frame_ids'][i-1])for i in a[field]if 1<=i<=len(t['frame_ids'])})
    frames={f:cols(f)for f in ('lid','cylinder_side','fan','base')}
    s=t['shape_fit'];w,h=t['sz'];diam=(w+h)/2
    def reason():
        if a['kind']!='upright_tank':return 'different_class'
        if frames['fan']:return 'fan_present'
        if len(frames['cylinder_side'])<2 or not frames['lid'] or not frames['base']:return 'missing_lid_side_or_support'
        if a['confidence']<80:return 'weak_class'
        if (not .62<diam<2.68 or not .78<h/w<=1.02 or not .70<t['height']/diam<2.95):return 'shape_or_scale'
        if s['angular_bins']<26 or s['radial_mad']>.185 or s['outer_support']>.17 or s['central_support']<.89:return 'noncircular_depth'
        if v and v['kind']not in ('tank','other','unknown')and v['confidence']>=62:return 'competing_'+v['kind']
        if not v or v['kind']!='tank' or v['feature']!='upright_cylinder' or v['confidence']<71 or len(v['depth_agreement'])<2:return 'no_second_identification'
        return 'consider'
    return dict(key=k,id=t['id'],kind=a['kind'],confidence=a['confidence'],reason=reason(),image_features=frames,measurements=t,cue=a['evidence'],
                rival=v.get('kind'),feature=v.get('feature'))
def report(require=True):
    ledger=[];incomplete=[];n=0;miss=0;sources={};total=0
    for k in readlist():
        dest=TANK/k;file=dest/'targets.json'
        if not file.exists():continue
        q=DATA/k;data=load(file);votes=volume_decisions(q);n+=1
        need(data['primary']==digest(q/'primary.json') and data['key']==k,'different primary')
        records={file.name:digest(file)};miss+=len(data['missing']);total+=data['all']
        for page in data['pages']:
            im=dest/page['file'];reply=im.with_suffix('.json')
            need(digest(im)==page['sha'],'upright chip drift')
            if not reply.exists():incomplete.append(str(reply));continue
            items=load(reply)['findings']
            records[reply.name]=digest(reply)
            for index,t in enumerate(page['rows']):
                found=[v for v in items if v['id']==t['id']]
                if len(found)!=1 and require:
                    pp=dest/(im.stem+'_row'+str(t['id'])+'.png')
                    if not pp.exists():
                        sheet=cv2.imread(str(im))
                        need(sheet.shape[0]%len(page['rows'])==0,'invalid grid')
                        need(cv2.imwrite(str(pp),np.split(sheet,len(page['rows']))[index]),'chip recovery')
                    note=dict(file=pp.name,sha=digest(pp),rows=[t])
                    if request_missing(k,note):
                        alt=pp.with_suffix('.json')
                        found=[v for v in load(alt)['findings']if v['id']==t['id']]
                        records[alt.name]=digest(alt);records[pp.name]=note['sha']
                if len(found)!=1:
                    incomplete.append(str(reply)+'#'+str(t['id']));continue
                row=inspect(k,t,found[0],votes.get(t['id'],{}))
                row['page']=page['file'];ledger.append(row)
        sources[k]=records
    c=[o for o in ledger if o['kind']=='upright_tank']
    print('reviewed',len(ledger),'missing angle',miss,'all',total,'sites x buildings',n,'incomplete pages',len(incomplete))
    print('different categories',Counter(t['kind']for t in ledger));print('tanks',Counter(t['reason']for t in c))
    for o in c:
        if o['confidence']>=75:print(o['key'],o['id'],o['confidence'],o['reason'],o['rival'],o['cue'])
    if require:
        need(not incomplete and len(ledger)+miss==total,'incomplete upright review: '+str(incomplete[:4]))
        commit(R/'tanks.json',dict(records=ledger,buildings=n,sources=sources,missing=miss,total=total,proposals=len(c),consider=[o for o in c if o['reason']=='consider']))
    return ledger
if __name__=='__main__':report('--partial'not in sys.argv)
