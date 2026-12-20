from t09_terrain import *
def withhold(raw,water,h):
 outside=np.where(h,np.nan,raw);block=water&~h
 a=anchors(outside,block);z,_=predict(a,block,h)
 ring=nd.binary_dilation(h,iterations=3)&~h&np.isfinite(a)
 return z,a[ring]
def test(s,mode,batch='rc5-dev'):
 out=work(s,batch)/mode;f=np.load(out/'terrain.npz');raw=f['raw'];water=f['water']
 rows=[];H,W=raw.shape
 # Fixed diagnostic positions, no resampling for poor coverage. Independent holdback unused.
 for k in [9,19,39]:
  for y in np.linspace(24,H-25,5,dtype=int):
   for x in np.linspace(24,W-25,6,dtype=int):
    ix=np.s_[max(y-k//2-30,0):y+k//2+31,max(x-k//2-30,0):x+k//2+31]
    yy,xx=np.mgrid[:H,:W];h=((abs(yy-y)<=k//2)&(abs(xx-x)<=k//2))[ix]
    z,b=withhold(raw[ix],water[ix],h)
    true=raw[ix][h];pred=z[h];valid=np.isfinite(true)&~water[ix][h]
    done=valid&np.isfinite(pred);rough=np.ptp(np.percentile(b,[5,95])) if len(b) else None
    rows.append(dict(x=x,y=y,size=k*.5,n=k*k,reference=valid.sum(),predicted=np.isfinite(pred).sum(),matched=done.sum(),coverage=done.sum()/int(valid.sum()) if valid.any() else None,rough=rough,err=quant(abs(pred[done]-true[done])),flat=quant(abs(np.median(b)-true[done])) if len(b) else None,eligible=valid.mean()>=.8 and done.sum()>=valid.sum()*.8))
 save(out/'windows.json',rows)
 print(s,'development window summary',len(rows),sum(r['eligible'] for r in rows),quant([r['err']['p50_p90_max'][1] for r in rows if r['eligible']]))
if __name__=='__main__':
 for s in sys.argv[2:] or SITES:test(s,sys.argv[1])
