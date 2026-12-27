"""Where did matching rays go? Preserve the locked result, even for losses."""
from topology_base import *
from assembly2 import locked
import registered as rg,views
from pixelcheck import rays,render
def intervals(d):return np.where(np.isfinite(d),np.searchsorted(np.array([.30,.50,.80],dtype='f'),d),4)
def run():
    s=os.environ['SITE'];lock=locked(P2);rows,old,sc=scene11(s,bundles('.'));inv=load('inventory.json');cams=rg.Cameras();out=P2/'assessment'/s
    state=load(out/'state.json');report=[]
    for k,r in state['selected'].items():
        c=inv[k];base=combine(old[k]);alt=combine(read_parts(P2/r['artifact']))
        q=sh.from_geojson(r['polygon']);p=sh.from_geojson(c['roof'])
        rec=load(out/(k+'.json'))['cameras']
        matrix={g:np.zeros((5,5),'int64')for g in ROLES}
        detail={g:Counter()for g in ROLES};observations=[]
        for frame in cams.rows(c):
            role=frame['role'];cam,_=views.read(frame)
            y,x,z,inside=rays(c,cam)
            a=render(cam,*base)[0][y,x];b=render(cam,*alt)[0][y,x]
            x0=intervals(abs(a-z));x1=intervals(abs(b-z))
            table0=np.bincount(x0*5+x1,minlength=25).reshape(5,5)
            matrix[role]+=table0
            new=(x0!=4)&(x1==4)
            if not new.any():continue
            xyz=(np.c_[x[new]+.5,y[new]+.5,np.ones(new.sum())]@np.linalg.inv(cam['K']).T*z[new,None])@cam['R']+cam['C']
            outside=~sh.contains_xy(q,*xyz[:,:2].T)
            rel=xyz[:,2]-c['base'];anchor=(a-z)[new]
            tall=np.abs(xyz[:,2]-c['z0'])<.60
            cnt=dict(added=int(new.sum()),outside=int(outside.sum()),old_inside=int(inside[new].sum()),low=int((rel<2.50).sum()),near_nominal_top=int(tall.sum()),prior_front=int(np.sum(anchor<-.8)),
                     prior_behind=int(np.sum(anchor>.80)),outside_matched30=int(np.sum(outside&(x0[new]==0))))
            detail[role].update(cnt)
            observations.append(dict(role=role,frame=frame['index'],**cnt))
        for role in ROLES:
            m=matrix[role];b=rec[role]['review11'];a=rec[role]['review13']
            need(m.sum()==b['n']==a['n'],'transition population')
            for j,h in enumerate(CUTS):
                key='within'+str(h);need(m[:j+1].sum()==b[key]and m[:,:j+1].sum()==a[key],('threshold',s,k,role,h))
            need(m[4].sum()==b['missing']and m[:,4].sum()==a['missing'],'miss population')
            part=dict(site=s,id=k,role=role,mode=r['choice'],n=int(m.sum()),transitions=m,
                missing_before=int(m[4,:].sum()),missing_after=int(m[:,4].sum()),new_misses=int(m[:4,4].sum()),returned=int(m[4,:4].sum()),
                from_30=int(m[0,4]),from_80=int(m[:3,4].sum()),from_outside80=int(m[3,4]),gain30=int(m[1:,0].sum()),loss30=int(m[0,1:].sum()),detail=detail[role])
            print(s,k,role,part['new_misses'],part['returned'],part['from_30'],part['from_80'],detail[role]['outside'],flush=True)
            report.append(part)
        save(out/(k+'-misses.json'),observations)
    save(out/'transitions.json',dict(locked=lock,rows=report,labels=['within30','30to50','50to80','above80','no_hit']))
if __name__=='__main__':run()
