from support import *
from profiles import height,slope_test
import support
from functools import partial
case,j,A=runtime();U=A['U'];P=sh.from_geojson(case['roof']);tr=U[A['fold']!=0];X=U[A['fold']==0];R=learn(P,tr)
def trials(raw,wt,bound,n):
    # test robust re-weighting according to residuals and asymmetry to favour support beneath overhangs
    for scheme in ('mean','robust','soft','lower','strong','mid','mix','lowerHuber'):
        z=raw
        for i in range(1 if scheme=='mean' else 4):
            e=raw-z
            W={'mean':1.,'robust':1/np.sqrt(1+(e/.12)**2),'soft':1/(1+(e/.18)**2),'lower':np.where(e>0,.4,1.),
             'strong':np.where(e>0,.18,1.),'mid':np.where(e>0,.6,1.),'mix':np.where(e>0,.55,1.)/np.sqrt(1+(e/.15)**2),'lowerHuber':np.where(e>0,.38,1.)/np.sqrt(1+(e/.1)**2)}[scheme]
            z=project(raw,wt*W,bound,n)
        yield z
p0=support.project
def capture(z,wt,bnd,n):
    global args
    args=z,wt,bnd,n;return z
support.project=capture
for kw in [dict(prior=.68),dict(prior=.40,reg=.22)]:
    q=envelope(P,tr,R,grade=.875,**kw)
    for z in trials(*args):
        q['z']=z.ravel();err=abs(height(q,X[:,:2])-X[:,2]);print(np.percentile(err,[50,80,90,95]).round(4),'counts',sum(err>.3),'slope',slope_test(q,tr)['grade'][3:].round(4))
