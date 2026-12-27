"""Optional second silhouette for wide gates, using side rails and a dominant vertical wall facet.
A jagged edge or a folded wall is not a licence to bend a physical garage door."""
from frames4 import *
from bases4 import base
def rail_profiles(face,rect):
    x,y,r,t=map(int,rect);w=r-x;h=t-y;s=face.step
    need(w*s>2.0 and h*s>=1.48 and w*s<9.3 and h*s<5.8,'extent')
    photo=face.gray
    def prof(patch):
        z=median(patch,0);z[np.isfinite(patch).mean(0)<.42]=np.nan
        return z
    horizontally=prof(photo[y+round(h*.15):y+round(h*.82),:])
    vertically=prof(photo[:,x+round(w*.13):x+round(w*.87)].T)
    def edges(raw,p,n,side,vertical=False):
        result=[]
        rad=max(1,round(.11/s))
        for j in range(max(1,p-round(n*.12)),min(len(raw),p+round(n*.18)+1)):
            L=median(raw[max(j-rad,0):j]);R=median(raw[j:min(j+rad,len(raw))])
            if not np.isfinite(L+R):continue
            d=(L-R)*side
            if d>=13:result.append((min(d,100)-abs(j-p)*s*14,j))
        return sorted(result,reverse=True)[:6]
    l=edges(horizontally,x,w,1);b=edges(horizontally,r,w,-1)
    u=edges(vertically,y,h,1,True)+[(0,y)];v=edges(vertically,t,h,-1,True)+[(0,t)]
    trials=[]
    for sl,L in l:
        for sr,R in b:
            if min(sl,sr)<8 or not .84*w<=R-L<=1.11*w:continue
            for st,T in u:
                for sb,B in v:
                    if (L,T,R,B)==tuple(rect)or not .87*h<=B-T<=1.10*h:continue
                    area=(B-T)*(R-L)/(h*w);delta=abs((L+R-x-r)/(2*w))+abs((T+B-y-t)/(2*h))
                    if area<.82 or delta>.115:continue
                    score=sl+sr+.28*st+.14*sb-110*delta-30*abs(area-1.)
                    trials.append((score,(L,T,R,B),[sl,sr,st,sb]))
    return sorted(trials,reverse=True)
def alternate_gate(face,rect,desc,prop,candidate):
    need(prop['kind']in('garage','shutter')and prop['confidence']>=75 and desc['contrast']>=14,'weak gate')
    trials=rail_profiles(face,rect)
    for score,attempt,strength in trials[:96]:
        try:
            p,q,H,n,bind=face.host(attempt)
            need(bind['visible']>.66 and bind['inplane_fraction']>=.972,'incomplete plane')
            need(length(p-q)/H<=3.5,'gate aspect')
            diagnosis=dict(desc,quality='gate_rails',original=rect,rails=strength,method='recast_on_one_wall')
            ob=group_model(face,attempt,diagnosis,prop,candidate)
            need(ob['kind']=='shutter','wrong gate')
            return ob
        except ValueError:pass
    raise ValueError('no second frame on one wall plane')
def recover(k,obs,rejections,h):
    q=DATA/k;failed=[o for o in rejections if o['candidate'].startswith('face')and o['reason']in ('multiple wall depths','wall discontinuity','corner off host')]
    if not failed:return [],[]
    groups=load(q/'openings.json')['groups'];added=[];notes=[];sides={}
    for d in failed:
        _,j,i=d['candidate'].split('_');o=groups[int(j)];s=o['side']
        if o['kind']not in ('garage','shutter'):continue
        if s not in sides:sides[s]=Wall(q,s,h)
        side=sides[s];label='gate_'+d['candidate']
        try:
            rect,desc=side.group(o)[int(i)]
            ob=alternate_gate(side,rect,desc,o,label)
            need(not any(duplicate(ob,x)for x in obs+added if 'side'in x['evidence']and 'rect'in x['evidence']),'duplicate')
            added.append(ob)
        except ValueError as exc:notes.append(dict(candidate=label,reason=str(exc)))
    return added,notes
def run():
    out=[]
    for k in readlist():
        a=load(D/'runs/adjudicated'/k/'plan.json')
        if not any(i['candidate'].startswith('face')for i in a['rejected']):continue
        ob,notes=recover(k,a['objects'],a['rejected'],base(k))
        if not ob and not notes:continue
        print(k,[o['candidate'] for o in ob],[n['reason']for n in notes],flush=True)
        out.append(dict(key=k,added=[i['candidate']for i in ob],notes=notes))
        for o in ob:
            s=o['evidence']['side'];im=cv2.imread(str(DATA/k/('side%d.png'%s)))
            x,y,b,t=map(int,rect_xywh(o));cv2.rectangle(im,(x,y),(b,t),(21,229,150),2)
            cv2.imwrite(str(D/'docs'/(k.replace('/','_')+o['candidate']+'.jpg')),im)
    commit(D/'docs/gates.json',out)
if __name__=='__main__':run()
