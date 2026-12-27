from rays4 import *
from quick import gallery
for key in sys.argv[1:]:
    q=DATA/key
    if not (q/'rays.json').exists():continue
    r=Roof(q)
    g=load(q/'rays.json')['tracks']
    print(key,'tracks',len(g))
    im=cv2.imread(str(q/('survey.png' if (q/'survey.png').exists() else 'roof.png')))
    for i,c in enumerate(g):
        p=np.array(c['xy']);u=np.array(c['u'])
        a=r.pixels(p-.5*c['w']*u);b=r.pixels(p+.5*c['w']*u)
        color=(120,240,120) if c['n']>=4 else (50,170,245)
        cv2.line(im,tuple(a),tuple(b),color,2)
        cv2.putText(im,str(i),tuple(a),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3)
        cv2.putText(im,str(i),tuple(a),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
        if i<20:print(i,c['n'],' '.join('%.2f'%e for e in [*p,c['w'],math.degrees(math.atan2(*u[::-1])),c['above'],c['rms'],c['grade'],c['contrast']]))
    cv2.imwrite(str(D/'docs'/(key.replace('/','_')+'_rays.png')),im)
