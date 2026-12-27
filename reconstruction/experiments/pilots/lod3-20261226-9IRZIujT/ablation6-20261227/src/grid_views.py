from inputs import *
from sheets import grid
panels={
"village_farm/B082":[19,22,54],
"village_farm/B055":[23,24,110],
"plymouth/B004":[254,257,1250],
"b_block/B001":[34,36,79],
"industrial/B045":[287,442,457],
"a_full/B001":[679,759,761],
}
for key,ids in panels.items():
    for row,c in cameras(key):
        i=row["i"]
        if i not in ids: continue
        h,w=c["rgb"].shape[:2]
        scale=min(1.,1250/max(w,h))
        W,H=round(w*scale),round(h*scale)
        im=grid(c["rgb"],W,H)
        m=host(key)
        _,idx=render(c,m["xyz"],m["f"])
        for p in cv2.findContours((idx>=0).astype("u1"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            cv2.polylines(im,[np.rint(p*np.array([W/w,H/h])).astype("i")],True,(55,255,90),1)
        cv2.imwrite(str(ROOT/"reference"/f"{key.replace('/','_')}__{i}.jpg"),im)
        print(key,i,W,H)
