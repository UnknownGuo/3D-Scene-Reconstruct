from inputs import CASE_KEYS, ROOT, cameras, host, render, cv2, np

def grid(rgb,width,height):
    a=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA)
    for x in range(0,width,50):
        cv2.line(a,(x,0),(x,height-1),(220,220,220),1)
        cv2.putText(a,str(x),(x+2,13),cv2.FONT_HERSHEY_PLAIN,.7,(22,22,22),1)
    for y in range(50,height,50):
        cv2.line(a,(0,y),(width-1,y),(220,220,220),1)
        cv2.putText(a,str(y),(1,y+13),cv2.FONT_HERSHEY_PLAIN,.7,(22,22,22),1)
    return a

def sheet():
    for key in CASE_KEYS:
        rows=list(cameras(key))
        tiles=[]
        W,H=288,238
        mesh=host(key)
        for rec,c in rows:
            h,w=c["rgb"].shape[:2]
            s=min((W-6)/w,(H-24)/h)
            n,m=round(w*s),round(h*s)
            _,f=render(c,mesh["xyz"],mesh["f"])
            tile=np.full((H,W,3),245,np.uint8)
            im=cv2.resize(c["rgb"],(n,m),interpolation=cv2.INTER_AREA)
            borders,_=cv2.findContours((f>=0).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for points in borders:
                cv2.polylines(im,[np.rint(points*np.array([n/w,m/h])).astype('i')],True,(105,255,78),1)
            tile[23:23+m,3:3+n]=im
            cv2.putText(tile,f"{rec['i']}  {w}x{h}  z={rec['dir'][2]:.2f}",(4,16),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),1)
            tiles.append(tile)
        while len(tiles)%4:tiles.append(np.full_like(tiles[0],245))
        cv2.imwrite(str(ROOT/'reference'/(key.replace('/','_')+'_sheet.jpg')),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]),[cv2.IMWRITE_JPEG_QUALITY,87])

if __name__=="__main__":sheet()
