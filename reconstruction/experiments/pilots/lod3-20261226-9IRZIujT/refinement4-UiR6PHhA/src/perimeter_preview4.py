"""Inspection sheets of the perimeter strips in their reference plane."""
from perimeter_cameras4 import *
def show(label,first=0):
    d=D/'perimeter'/label;cards=[]
    for path in sorted(d.glob('*/*/strips.json')):
        entry=load(path);obs=load(path.parent/'scan.json');key=entry['key']
        if first==0 and obs['prior']:continue
        if first==1 and not obs['prior']:continue
        for rec in entry['records']:
            r=obs['rows'][rec['seq']]
            with np.load(path.parent/rec['file'])as f:
                im=f['pixels'];arr=f['eye'];mask=f['valid']
            ids=[0,np.argmin(arr[:,1]),np.argmax(arr[:,1])]
            pieces=[]
            for i in ids:
                piece=cv2.resize(im[i],(267,90));V=np.array([(.0-rec['offset'][1])/rec['step'][1],(.5-rec['offset'][1])/rec['step'][1]])/im.shape[1]*90
                for v in V:cv2.line(piece,(0,int(v)),(9,int(v)),(0,254,255),2)
                pieces.append(piece)
            card=np.vstack(pieces);card=cv2.copyMakeBorder(card,2,23,2,2,cv2.BORDER_CONSTANT,value=(21,24,23))
            caption=f"{key[:2]}{key[-4:]}-{r['seq']} {r['length']:.1f}m  h{r['crest'][1]:.2f} p{r['persistent']:.2f}"
            cv2.putText(card,caption,(7,286),cv2.FONT_HERSHEY_SIMPLEX,.46,(250,248,243),1,cv2.LINE_AA)
            cards.append(card)
    for i in range(0,len(cards),20):
        page=cards[i:i+20];page+=[np.zeros_like(cards[0])]*(20-len(page))
        panel=np.vstack([np.hstack(page[j:j+5])for j in range(0,20,5)])
        cv2.imwrite(str(D/'docs'/('strips_%d_%d.jpg'%(first,i//20))),panel)
    print('PERIMETER PRIMARY',first,len(cards))
if __name__=='__main__':show(sys.argv[1],int(sys.argv[2]))
