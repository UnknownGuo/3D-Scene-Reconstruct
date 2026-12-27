"""Check profile contact, complete parent retention, cropped source reprojection and optional Blender build."""
from ownership4 import read_release,read_assembly,write
from registry4 import *
from physical4 import Surface,primitive,vertices
from partcheck4 import surface,Hull,separation,EXACT
from rays4 import Roof,left
from chips4 import extract,grid
from lowmesh4 import footprint
from audit4 import verify_file
import numpy as np
import cv2,copy,itertools
cv2.setNumThreads(1)
def tris(p):
    return np.asarray(p['triangles'],int) if p['shape']=='mesh'else primitive(p['shape'])[1]
def triangles_hit(A,B,slop=EXACT):
    """Triangle SAT with extra in-plane normals for coplanarity. Absolute length in metres."""
    a0,a1=A.min(1),A.max(1);b0,b1=B.min(1),B.max(1)
    ij,kl=np.where(((a0[:,None,:]<=b1[None,:,:]+slop)&(b0[None,:,:]<=a1[:,None,:]+slop)).all(2))
    if not len(ij):return False
    for i in range(0,len(ij),1536):
        a=A[ij[i:i+1536]];b=B[kl[i:i+1536]]
        ea=np.roll(a,-1,axis=1)-a;eb=np.roll(b,-1,axis=1)-b
        na=np.cross(ea[:,0],ea[:,1])[:,None,:];nb=np.cross(eb[:,0],eb[:,1])[:,None,:]
        axes=np.concatenate([na,nb,np.cross(ea[:,:,None],eb[:,None]).reshape(len(a),9,3),np.cross(ea,na),np.cross(eb,nb)],1)
        n=np.linalg.norm(axes,axis=2)
        left=np.einsum('ijk,imk->ijm',axes,a-a[:,:1]);right=np.einsum('ijk,imk->ijm',axes,b-a[:,:1])
        gap=np.maximum(left.min(2)-right.max(2),right.min(2)-left.max(2))
        if np.any(np.all((n<1e-15)|(gap<=slop*n),axis=1)):return True
    return False
def geometry(o,host):
    pp=o['parts'];hulls=list(map(Hull,pp));n=len(pp)
    for p,h in zip(pp,hulls):
        need(h.closed and p['source']=='inferred'and p['basis']in ('image_fit','prior'),'provenance or volume')
    edges=[];reach={0}
    for i,j in itertools.combinations(range(n),2):
        a,b=hulls[i],hulls[j]
        if ((a.lo>b.hi+EXACT)|(b.lo>a.hi+EXACT)).any():continue
        if a.kind!='mesh'and b.kind!='mesh':ok=separation(a,b)<=EXACT
        else:ok=triangles_hit(a.v[tris(pp[i])],b.v[tris(pp[j])])
        if ok:edges.append([i,j])
    for _ in range(n):
        for i,j in edges:
            if i in reach or j in reach:reach.update([i,j])
    need(len(reach)==n,('unconnected parts',o['id'],edges,sorted(set(range(n))-reach)))
    a=hulls[0];low=a.v[:len(a.v)//2]
    z,_=host.sample(low)
    gap=float(np.max(abs(z-low[:,2])))
    need(np.isfinite(gap)and gap<.0036,'footprint not seated')
    pts=np.vstack([h.v for h in hulls]);model,_=host.sample(pts)
    clearance=float(np.min(pts[:,2]-model))
    need(np.isfinite(model).all()and clearance>-.004,'extra roof intersect')
    return dict(parts=n,links=edges,seat_gap_m=gap,clearance_m=clearance)
def reproduce(o,key,g,capture,high,folder,book,loaded,source,model):
    ev=o['evidence'];m=ev['measurement'];seq=ev['survey_entry'];q=DATA/key
    if m['role']=='high_cap':
        t=high['rows'][key]['raised'][seq-10000]
        need(m['center']==t['measurement']['center'] and m['altitude']==t['measurement']['altitude'],'moved centre or height')
        frames=t['frames'];r=Roof(q);half=34
        yy,xx=np.mgrid[-half:half+1,-half:half+1]
        xy=r.world(np.array(m['profile']['center'])+np.stack([xx,yy],-1)*t['step'])
        zz=np.full(xy.shape[:2],m['altitude'])
        xyz=np.dstack([xy,zz])
    else:
        t=capture['items'][seq];frames=capture['frames']
        xy=grid(t);z,_=g.sample(xy.reshape(-1,2))
        xyz=np.dstack([xy,z.reshape(xy.shape[:2])])
    need(ev['rectified_primary']==t['sha']==digest(folder/t['file']),'changed patch')
    need(ev['frame_ids']==[frames[i]['i']for i in m['positions']]and len(set(ev['frame_ids']))>=2,'insufficient support')
    need(ev['observation_manifest']==digest(folder/'observations.json'),'typed references')
    if 'depth_sha'in m:need(m['depth_sha']==digest(q/'surface.npz'),'case surface')
    layer=int(m.get('layer',0));values=m['positions'];traces=[]
    if m['role']!='high_cap':xyz[:,:,2]+=t['heights'][layer]
    with np.load(folder/t['file'])as f:
        chips=f['pix'];masks=f['valid']if 'valid'in f.files else None
    for j in values:
        record=frames[j];identifier=record['i'];row=book[identifier];fid=row['name']
        need(row['sha']==record['sha'] and views.get_role(fid)=='primary' and row['source']==source['receipts'][fid],'camera not permitted')
        if identifier not in loaded:
            p=q/'primary'/row['file']
            need(digest(p)==row['sha'],'crop hash changed')
            with np.load(p)as f:loaded[identifier]=dict(f)
        rgb,valid=extract(loaded[identifier],xyz)
        need(np.array_equal(rgb,chips[j,layer]) and (masks is None or np.array_equal(valid,masks[j,layer])),'pixel mismatch '+key+'/'+o['id'])
        traces.append(identifier)
    return traces
def audit(label='detailed',files=True):
    out,seal=read_release(label);src,old=read_release('hardware');stamp=load(src/'verified.json');ledger=load(out/'additions.json')
    root=D/'extra/hardware';high=load(root/'heights.json')
    need(stamp['lock']==seal['hardware_parent']==ledger['original']==digest(src/'locked.json') and seal['additions']==digest(out/'additions.json'),'extra drift')
    need(ledger['heights']==digest(root/'heights.json') and high['original']==ledger['source']==digest(root/'detections.json'),'extra receipts')
    ids=load(root/'index.json')
    need(ids['source']==stamp['lock'] and load(root/'detections.json')['source']==digest(root/'index.json'),'patch provenance')
    raw=load(root/'detections.json');expected=sum(raw['retained'].values())+high['stats'].get('matched',0)
    keyhash=digest(out/'locked.json')
    need(set(seal['keys'])==set(old['keys'])==set(ids['rows']),'missing building')
    rows={};tally=Counter();classify=Counter();receipts=[];count=0
    for k,ref in seal['keys'].items():
        need(ref['geometry']==old['keys'][k]['geometry'],'baseline deformation')
        need(digest(out/k/'geometry.npz')==ref['geometry'] and digest(out/k/'assembly.json')==ref['assembly'],'extra output drift')
        count+=ref['active']
        if files:receipts.append(verify_file(out/k/'Building.blend',seal,keyhash,[k]))
        if k not in ledger['accepted']:
            need(ref==old['keys'][k],'unrecorded changes')
            continue
        m,host,active=read_assembly(out,seal,k);prior,pmesh,kept=read_assembly(src,old,k)
        need(m['objects'][:len(prior['objects'])]==prior['objects']and m['small_roof']['parent']==old['keys'][k]['assembly'],'modified existing groups')
        extra=active[len(kept):]
        need(len(extra)>0 and len(extra)==m['small_roof']['group_count'] and [o['id']for o in extra]==[x['id']for x in ledger['accepted'][k]],'extra selection drift')
        need(set(o['id']for o in active)==set(o['id']for o in kept)|set(o['id']for o in extra)and len(set(o['id']for o in active))==len(active),'duplicated ids')
        need(sum(len(o['parts']) for o in active)==m['parts']==ref['parts']and len(active)==ref['active']==m['group_count'],'part count')
        need(Counter(o['kind']for o in active)==m['kinds'],'class count')
        folder=root/k;raw=load(folder/'observations.json');q=DATA/k
        need(ids['rows'][k]==digest(folder/'observations.json')and raw['record']==old['keys'][k]['assembly'],'source assembly')
        cam=load(q/'primary.json');source=load(q/'source.json')
        need(m['inputs']['primary.json']==digest(q/'primary.json')and cam['key']==k and source['role']=='modeling'and cam['source']==digest(q/'input_lock.json'),'camera source')
        book={w['i']:w for w in cam['rows']};used={};units=[]
        g=Surface(host);traces=[footprint(u['parts'])for u in kept]
        for o in extra:
            value=geometry(o,g)
            value['id']=o['id'];value['kind']=o['kind']
            value['primary']=reproduce(o,k,g,raw,high,folder,book,used,source,m)
            poly=footprint(o['parts'])
            need(all(poly.distance(t)>=.041-1e-7 for t in traces),'duplicate area')
            traces.append(poly);units.append(value);classify[o['kind']]+=1
            tally.update(parts=value['parts'],groups=1,view_links=len(value['primary']))
        rows[k]=units
        tally.update(changed=1,new_buildings=int(not kept),source_crops=len(used))
        print(now(),k,len(units),len(used),flush=True)
    if files:
        for site in sorted({k.split('/')[0]for k in seal['keys']}):
            receipts.append(verify_file(out/site/'Scene.blend',seal,keyhash,[k for k in seal['keys']if k.startswith(site+'/')]))
    summary=ledger['summary'];tally.update(total_groups=count,total_parts=sum(u['parts']for u in seal['keys'].values()),covered=sum(bool(t['active'])for t in seal['keys'].values()),
        dropped=sum(len(t)for t in ledger['rejected'].values()))
    need(tally['dropped']+tally['groups']==expected and all(summary.get(k,0)==tally[k]for k in ['groups','parts','total_parts','total_groups','dropped','changed','covered','new_buildings']),'audit tally')
    need(classify==ledger['classes']and not ledger['scored'],'class claims')
    cert=dict(source=stamp['lock'],lock=keyhash,summary=tally,classes=classify,files=len(receipts),primary_only=True,formal=False,
        max_seat_gap_m=max((x['seat_gap_m']for t in rows.values()for x in t),default=None),
        max_part_io_m=max((r['max_part_io_m']for r in receipts),default=None),rows=rows)
    write(out/('verified.json'if files else'contacts.json'),cert)
    print('EXTRA VERIFIED',tally,classify,len(receipts),cert['max_seat_gap_m'],flush=True)
if __name__=='__main__':audit(sys.argv[1],'--no-files'not in sys.argv)
