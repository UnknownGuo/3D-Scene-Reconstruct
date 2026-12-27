"""Actual object and terrain section, with the two different wheel measurements."""
from verify_all import *
from PIL import Image,ImageDraw,ImageFont
import csv
S=2
ink='#142D3E';muted='#475E6D';teal='#00695D';blue='#2248B0';clay='#AA452A';rule='#D4DEE2';bg='#F3F6F7'
W,H=1800,1100
img=Image.new('RGB',(W*S,H*S),bg);d=ImageDraw.Draw(img)
@lru_cache(None)
def font(size,bold):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold'if bold else 'Regular')+'.ttc',size*S,index=2)
def label(x,y,t,sz=24,color=ink,bold=False,anchor='lm'):
 d.text((round(x*S),round(y*S)),t,fill=color,font=font(sz,bold),anchor=anchor)
def line(x,y,u,v,c=rule,w=1):
 d.line(tuple(round(t*S)for t in (x,y,u,v)),fill=c,width=max(1,round(w*S)))
def rect(x,y,u,v,c):
 d.rectangle(tuple(round(t*S)for t in (x,y,u,v)),fill=c)
def panel(x,y,w,h):
 d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=18*S,fill='white')
def dot(x,y,r,c):
 d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
def slices(t,m,u,v,Y):
 # Intersect each original triangle with a vertical plane through the nominal wheel centres.
 local=t[:,:,:2]-m[:2,3]
 coords=np.stack([local@u,t[:,:,2]],axis=-1);h=local@v-Y
 sel=(h.min(1)<=0)&(h.max(1)>0)
 for q,z in zip(coords[sel],h[sel]):
  pts=[]
  for j in range(3):
   if (z[j]>0)!=(z[j-1]>0):
    pts.append(q[j]+z[j]/(z[j]-z[j-1])*(q[j-1]-q[j]))
  if len(pts)==2:yield np.array(pts)
def draw_case():
 summary=load(E/'qa/summary.json')
 case=max((x for x in csv.DictReader(open(E/'qa/vehicles.csv'))if x['kind']!='tracked'),key=lambda x:float(x['suspension_m']))
 site=case['site'];oid=case['id']
 q=load(E/'qa'/(site+'_cars.json'))['cars'][oid];a=load(E/'qa/actual'/(site+'.json'))['vehicles'][oid]
 m=np.array(q['transform'][0]);u=m[:2,0]/np.linalg.norm(m[:2,0]);v=np.array([-u[1],u[0]])
 loc=np.array(q['contacts']);coord=(loc[:,:2]-m[:2,3])@np.column_stack((u,v))
 parts=[]
 for key in q['ids']:
  x,f=arrays(exchange.read(OUT/site/(key+'.npz'),True));parts.append(x[f])
 surface=Actual(site);base=m[:2,3];corners=np.r_[base-3.8,base+3.8].reshape(2,2)
 tin=surface.subset(np.c_[corners,[0.,0.]])
 label(54,63,'坡地车辆装配核查',46,ink,True)
 label(1744,63,'7 个场景   /   574 辆轮式车   /   3 台履带车',26,teal,True,'rm')
 label(54,131,'净距按已输出的车辆和地形三角面计算。支点下方的 2,044 处地形为推断，264 处为占位。',28,muted)
 panel(48,184,898,786);panel(970,184,782,786)
 label(84,238,f'{site.title()}  ·  {oid}   同一辆车的两条纵剖线',28,ink,True)
 label(84,286,f'轮组相对车身下调最多 {q["suspension_m"]*100:.2f} cm，车身水平调整 {np.linalg.norm(q["offset_m"]):.2f} m。',23,muted)
 for i,sign in enumerate([1,-1]):
  ids=np.flatnonzero(coord[:,1]*sign>0);ids=ids[np.argsort(coord[ids,0])]
  center=coord[ids,1].mean();plane=573+i*314
  label(86,plane-218,'左侧' if not i else '右侧',22,muted,True)
  fac=142
  def screen(pt):return 491+pt[0]*fac,plane-(pt[1]-m[2,3])*fac
  for l,r in slices(tin,m,u,v,center):
   if min(l[0],r[0])>2.86 or max(l[0],r[0])< -2.86:continue
   lo,hi=sorted([l,r],key=lambda p:p[0])
   if hi[0]-lo[0]<1.e-9:continue
   if lo[0]<-2.86:lo=lo+(-2.86-lo[0])/(hi[0]-lo[0])*(hi-lo)
   if hi[0]>2.86:hi=lo+(2.86-lo[0])/(hi[0]-lo[0])*(hi-lo)
   line(*screen(lo),*screen(hi),clay,3.5)
  for j,t in enumerate(parts):
   for l,r in slices(t,m,u,v,center):line(*screen(l),*screen(r),ink if j==0 else teal,2.8 if j else 2.2)
  for j in ids:
   x,y=screen([coord[j,0],loc[j,2]])
   dot(x,y,4.5,blue)
   label(x,plane+49,f'{100*a["support_gaps_m"][j]:.2f}   /   {100*a["nominal_m"][j]:.2f} cm',21,ink,True,'mm')
  if not i:line(80,656,906,656)
 label(1006,238,'各场景最大净距',29,ink,True)
 for j,(caption,c)in enumerate([('整轮或履带端部',teal),('名义支点',blue)]):
  x=1010+j*313;rect(x,280,x+28,291,c);label(x+41,285,caption,23,c,True)
 x0=1190;scale=71
 for j in range(7):
  x=x0+j*scale;line(x,363,x,894,clay if j==6 else rule,2 if j==6 else 1)
  label(x,335,str(j),20,clay if j==6 else muted,False,'mm')
 label(x0+6*scale+44,335,'cm',20,muted)
 display=dict(b_block='B 区',village_farm='村塘农场',reservoir='水库',a_full='A 区全域',plymouth='Plymouth',industrial='工业区',vineyard='葡萄园')
 for idx,(s,r)in enumerate(summary['sites'].items()):
  y=397+idx*76
  label(1006,y,display.get(s,s),23,ink,True)
  if not r['vehicles']:label(x0+14,y,'无登记车辆',21,muted);continue
  for off,field,c in [(-12,'max_physical_m',teal),(12,'max_nominal_m',blue)]:
   val=r[field]*100;x=x0+val*scale
   rect(x0,y+off-6,x,y+off+6,c);lab=x+9 if val<5.25 else x0+6*scale+12
   rect(lab-3,y+off-11,lab+56,y+off+11,'white');label(lab,y+off,f'{val:.2f}',19,c,True)
 label(1008,926,'右侧红线为 6 cm 限值，两个最大值可来自不同轮位。',21,clay)
 label(52,1016,'左图按等比例取剖面。棕线为地形，蓝点为名义支点。轮下数值依次为整轮最小垂距和名义支点净距。',24,muted)
 label(52,1060,'整轮最小值可能位于剖面之外。结果仅检验三维模型中的装配关系，未独立测量车辆与路面高程。',24,muted)
 img.resize((W,H),Image.Resampling.LANCZOS).save(E/'qa/support.png')
if __name__=='__main__':draw_case()
