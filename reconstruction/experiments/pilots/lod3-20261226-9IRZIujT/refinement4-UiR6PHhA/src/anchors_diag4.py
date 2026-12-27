from frames4 import *
from bases4 import base
from coverage4 import tile
def one(k):
    a=load(D/'runs/final4'/k/'plan.json')
    failed=[o for o in a['rejected']if o['candidate'].startswith('face')and o['reason']in('wall discontinuity','multiple wall depths','corner off host')]
    if not failed:return []
    panels=[];q=DATA/k;groups=load(q/'openings.json')['groups']
    for s in set(groups[int(o['candidate'].split('_')[1])]['side']for o in failed):
        side=Wall(q,s,base(k));shot=side.photo.copy()
        data=np.nan_to_num(side.wall-np.nanmax(side.wall),nan=-4.)
        shade=cv2.applyColorMap(np.rint(np.clip((data+4)*60,0,255)).astype('u1'),cv2.COLORMAP_VIRIDIS)
        shade[~np.isfinite(side.wall)]=0
        hit=False
        for o in failed:
            _,j,i=o['candidate'].split('_');group=groups[int(j)]
            if group['side']!=s or group['kind']not in ('shutter','garage'):continue
            hit=True
            (x,y,b,t),info=side.group(group)[int(i)];patch=side.wall[y:t,x:b];valid=patch[np.isfinite(patch)]
            for m in [shot,shade]:cv2.rectangle(m,(x,y),(b,t),(0,250,251),1)
            print(k,'side',s,'score',group['confidence'],'wh',np.round([(b-x)*side.step,(t-y)*side.step],2),'area',round(len(valid)/patch.size,2),'q',np.round(np.percentile(valid,[5,10,25,50,75,90,95]),2)if len(valid)else'-',flush=True)
        if not hit:continue
        canvas=np.vstack([tile(shot,460,138),tile(shade,460,138)])
        cv2.putText(canvas,k+' '+str(s),(10,24),cv2.FONT_HERSHEY_SIMPLEX,.64,(225,243,185),2,cv2.LINE_AA)
        panels.append(canvas)
    return panels
def run(keys):
    shots=[]
    for k in keys:shots.extend(one(k))
    while len(shots)%3:shots.append(np.zeros_like(shots[0]))
    if shots:cv2.imwrite(str(D/'docs/failedShutters.jpg'),np.vstack([np.hstack(shots[i:i+3])for i in range(0,len(shots),3)]))
if __name__=='__main__':run(list(readlist()))
