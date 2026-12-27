from registry4 import *
from quick import gallery
for key in sys.argv[1:]:
    q=DATA/key
    if not (q/'primary.json').exists():continue
    rows=load(q/'primary.json')['rows'];p=np.load(q/'surface.npz')
    gt=p['Z'];g=np.nanmedian(gt)
    print(key,gt.shape,'spacing',round(float(p['step']),3),'z',np.nanpercentile(gt,[1,50,99]).round(2),'MVS',np.nanpercentile(p['depth']-gt,[10,50,90,99]).round(2),len(rows))
    frames=[]
    for f in sorted(rows,key=lambda z:-z['dir'][2]):
        C=dict(np.load(q/'primary'/f['file']));dist=((np.array([0,0,g])-C['C'])@np.array([0,0,1]))/-max(.1,f['dir'][2])
        im=C['rgb'];frames.append((str(f['i'])+' '+str(round(C['K'][0,0]/max(dist,1)))+'px/m '+str(np.round(f['dir'],2)),im))
    gallery(frames[:2]+frames[len(frames)//2:len(frames)//2+1]+frames[-1:],D/'docs'/(key.replace('/','_')+'.png'),2,710,545)
