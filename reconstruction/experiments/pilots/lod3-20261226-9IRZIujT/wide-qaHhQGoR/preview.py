"""Diagnostic views from the exact vertex/index arrays used in primary and review scoring."""
from measure_refined import mesh,primitive,pixelcheck,load,cv2,np,surface
from pathlib import Path
import sys,math
def unit(x):return np.asarray(x)/max(1.e-10,np.linalg.norm(x))
Z=np.array([0.,0.,1.])
paint=dict(enamel='f2f5ef',steel='9db1b7',aluminium='cbdadf',tube='19466e',dark='304a58',brass='cd8c48',pv='133d69',grid='7398b6',glass='286389',metal='c1cbce',wood='aa7250')
base={6:'eadfcb',7:'c6846b',16:'d6cec0',17:'adbdc2',18:'a9b6ba',19:'d8dadd',20:'397093',22:'819295'}
def rgb(col):return list(bytes.fromhex(col))[::-1]
def shade(v,f,materials,forward):
    a=v[f];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-9)
    n[(n@forward)<0]*=-1
    light=unit(forward+unit(np.cross(Z,forward))*.95+Z*.61)
    gain=.62+.14*n[:,2]+.36*(n@light).clip(0,1)
    return (materials*gain[:,None]).clip(0,255).astype('u1')
def image(dst,title,d,idx,col,scale=1.,limit=1280):
    h,w=d.shape
    canvas=np.empty((h,w,3),'u1');canvas[:]=[238,239,236]
    valid=idx>=0
    if valid.any():
        canvas[valid]=col[idx[valid]]
        # Modest contact shading based on local depth. No texture stylisation.
        penalty=np.zeros_like(d)
        safe=np.where(valid,d,1.e4).astype('f')
        for step in (2,6,15):
            near=cv2.erode(safe,np.ones((2*step+1,2*step+1),'u1'))
            penalty+=np.clip((safe-near)/max(.025,.008*step)-1.4,0,1)*.055
        canvas[valid]=(canvas[valid]*(1.-penalty[valid,None])).astype('u1')
    ratio=min(1/scale,limit/max(h,w))
    if ratio<.999:canvas=cv2.resize(canvas,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(dst/(title+'.png')),canvas,[cv2.IMWRITE_PNG_COMPRESSION,2])
def run(dst):
    b=np.load(dst/('visible.npz' if (dst/'visible.npz').is_file() else 'surface.npz'));spec=load(dst/'assembly.json')
    obs=[r for r in spec['objects'] if r['active']]
    vv,ff,ids=mesh(obs);v0=b['v'];f0=b['f']
    v=np.vstack((v0,vv));f=np.vstack((f0,ff+len(v0)))
    colors=[rgb(base.get(int(m),'c9cbcc')) for m in b['mat']]
    count={k:len(primitive(k)[1])for k in ('box','cylinder')}
    for o in obs:
        for p in o['parts']:colors.extend([rgb(paint[p['mat']])]*count[p['shape']])
    colors=np.array(colors,'f');assert len(colors)==len(f)
    C=dict(np.load(dst/'camera.npz'));view=unit(C['C']-v.mean(0))
    col=shade(v,f,colors,view)
    for name,fe in [('before',f0),('aligned',f)]:
        d,idx=pixelcheck.render(C,v,fe);image(dst,name,d,idx,col)
    def ortho(title,points,r,margin):
        r=unit(r);X=unit(np.cross(Z,r));Y=np.cross(r,X);R=np.stack((X,-Y,-r)).T
        h,w=1120,1728
        q=points@R;ctr=(q.max(0)+q.min(0))*.5
        factor=min(w/max(.1,np.ptp(q[:,0])),h/max(.1,np.ptp(q[:,1])))/margin
        xy=v@R-ctr;xy[:,:2]=xy[:,:2]*factor+[w/2,h/2]
        span=max(1.,np.abs(xy[:,2]).max()*1.1);xy[:,2]=1./(2.-xy[:,2]/span)
        d,idx=surface(xy,f,w,h);d=(2.-1./d)*span
        image(dst,title,d,idx,shade(v,f,colors,r),2)
    direction=np.array([.37,-1.,.76]);focus=v
    for k in ('solar_thermal','pv_array','clerestory','hvac','tank','window','door','vent','duct','chimney'):
        candidates=[i for i,t in enumerate(obs) if t['kind']==k]
        if not candidates:continue
        i=max(candidates,key=lambda k:obs[k]['review'].get('pixels',0))
        o=obs[i];p=o['parts'][0];pick=[i]
        if k=='solar_thermal':
            sill=next(x for x in o['parts'] if x['name']=='collector_sill')
            g=unit((np.array(sill['pos'])-p['pos'])[:2]);direction=np.r_[g+[.52*g[1],-.52*g[0]],.72]
        if k in ('door','window','clerestory'):
            normal=np.array(o['evidence']['host']['normal'])if k=='clerestory'else np.array(p['rotation'])[:,2]
            direction=np.r_[normal[:2]+[.29*normal[1],-.29*normal[0]],.29]
        if k=='pv_array':
            M=np.array(p['rotation']);g=unit(M[:,2]*np.sign(M[2,2]))
            direction=unit(g*1.1+unit(M[:,0])*.21+M[:,1]*.37+Z*.4)
        if k=='hvac':
            pick=[j for j in candidates if np.linalg.norm(np.array(obs[j]['parts'][0]['pos'])-p['pos'])<3.2]
        focus=vv[ff[np.isin(ids,pick)]].reshape(-1,3);break
    ortho('detail',focus,direction,1.32)
    angle=unit(direction[:2]);ortho('overview',v,np.r_[angle,1.16],1.12)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
