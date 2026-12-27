from rays4 import *
from quick import gallery
for key in sys.argv[1:]:
    q=DATA/key;r=Roof(q);fr=[]
    print('case',key,r.s,r.zz,r.low,r.high, np.nanpercentile(r.Z,[10,20,40,60,80,95]))
    for f,C in primary(q,False):
        obs=patches(r,C,f['i'])
        obs=[o for o in obs if abs(o['u'][0])>.95 and o['level']>197 and o['score']>.6]
        print('view',f['i'],np.array(f['dir']).round(2),len(obs))
        if len(obs)>=4:print(' '.join(f"{o['p'][0]:.1f},{o['p'][1]:.1f}:{o['w']:.1f}/{o['z0']-r.zz if o['z0']else -99.:.1f}"for o in obs[:20]))
        v=C['rgb'].copy()
        for item in obs:
            p=item['uv'];d=item['axis']*item['pixels']/2
            cv2.line(v,tuple((p-d).round().astype(int)),tuple((p+d).round().astype(int)),(22,190,250),2)
        fr.append((str(f['i']),v))
    gallery(fr,D/'docs'/(key.replace('/','_')+'_m.jpg'),4,390,308)
    row=[]
    for y in np.arange(5,16.5,.25):
        xy=np.c_[np.arange(13,29,.04),np.full(400,y)];a=r.at(xy)
        row.append(np.r_[y,np.nanmedian(r.Z[a]),np.nanpercentile(r.d['depth'][a],[50,88]),(r.d['counts'][a]>2).mean()])
    print(np.array(row).round(2))
