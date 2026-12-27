"""Render the measured y-section of the largest proportional crown adjustment."""
from figure import *
from build_library import csg
def getmesh(path):
 q=exchange.read(path,True)
 return csg(q['v'],q['f'])
def section(g,y):
 rings=g.slice(y).to_polygons()
 if not rings:return sh.Polygon()
 return sh.build_area(sh.MultiLineString([np.vstack((r,r[0]))*[1.,-1.]for r in rings]))
def project(xs,cx,cy,px,x0,y0):
 return [(int(round((x0+(x-cx)*px)*S)),int(round((y0-(y-cy)*px)*S)))for x,y in xs]
def area(shape,bounds,center,scale,origin,fill,stroke,width=1.7):
 cut=shape.intersection(sh.box(*bounds))
 args=(*center,scale,*origin)
 for p in sh.get_parts(cut):
  if p.geom_type!='Polygon':continue
  coords=project(p.exterior.coords,*args)
  if fill:d.polygon(coords,fill=fill)
  for inner in p.interiors:
   d.polygon(project(inner.coords,*args),fill='white')
 for edge in sh.get_parts(shape.boundary.intersection(sh.box(*bounds))):
  if edge.geom_type=='LineString':d.line(project(edge.coords,*args),fill=stroke,width=round(S*width),joint='curve')
def cutpanel(a,b,z,rect0,center,wsize,scale_len,scale_lab,highlight,xview=None):
 x,y,w,h=rect0
 factor=w/wsize;hsize=h/factor;cx,cy=center
 bounds=(cx-wsize/2,cy-hsize/2,cx+wsize/2,cy+hsize/2)
 boxcenter=(x+w/2,y+h/2)
 rect(x,y,x+w,y+h,'#F7FAFC')
 args=(bounds,center,factor,boxcenter)
 area(b,*args,'#AFC5DF','#385C8C')
 area(a,*args,'#A6D8C5','#116455')
 if highlight:area(z,*args,'#C94627','#9D321B',1.4)
 if xview:
  p=xview
  c=project([(p[0],p[1]),(p[0]+p[2],p[1]+p[3])],cx,cy,factor,*boxcenter)
  d.rectangle([c[0][0],c[1][1],c[1][0],c[0][1]],outline='#AC4128',width=3)
 length=scale_len*factor
 t=x+w-20;u=y+h-20
 rect(t-length-10,u-42,t+8,u+10,'#F7FAFC')
 line(t-length,u,t,u,ink,2);line(t-length,u-4,t-length,u+4,ink,2);line(t,u-4,t,u+4,ink,2)
 label(t-length/2,u-22,scale_lab,18,ink,True,'mm')
def render(run,saved):
 root=E/'runs'/run
 receipt=load(root/'run.json');records=load(root/'qa/dual.json')
 pairs=records['objects'];summary=records['summary']
 changed=sorted(pairs.items(),key=lambda item:item[1]['retained_fraction'])
 name,info=changed[0];s,k=name.split('/')
 oid=next(iter(info['replacements']))
 assert '/'not in oid
 old=getmesh(OUT/s/(k+'.npz'))
 alt=getmesh(P/receipt['overlay']/s/(oid+'.npz'))
 post=getmesh(root/'out'/s/(k+'.npz'))
 assert abs(old.volume()-info['volume_before_m3'])<1.e-6
 assert abs(post.volume()-info['volume_after_m3'])<1.e-6
 source,obstacle,new=(g.rotate((90,0,0))for g in (old,alt,post))
 cross=source^obstacle
 assert abs(cross.volume()-info['overlap_m3'])<1.e-7
 domain=np.asarray(cross.bounding_box()).reshape(2,3)
 y=max(np.linspace(domain[0,2],domain[1,2],80)[1:-1],key=lambda v:section(cross,v).area)
 a,b,z,c=[section(x,y)for x in (source,obstacle,cross,new)]
 assert c.intersection(b).area<1.e-8
 x0,y0,x1,y1=z.bounds;center=((x0+x1)/2,(y0+y1)/2)
 close=max(x1-x0,2.1*(y1-y0))*1.65
 title={'village_farm':'村塘','a_full':'A 区','plymouth':'Plymouth'}
 label(52,66,'屋檐与树冠的局部避让',45,ink,True)
 label(1744,66,'V3   /   双版本联合装配',27,teal,True,'rm')
 label(54,132,f'仅调整了原来与屋顶交叠的 {len(pairs)} 个树冠，其余 7,631 件物体与前一版逐文件一致。',29,muted)
 panel(47,180,825,790);panel(896,180,857,790)
 label(80,230,f'{title.get(s,s)}   {k} 与 {oid}    ·    Y = {y:.3f} m',28,ink,True)
 for i,(name,color)in enumerate([('树冠','#16816B'),('新屋顶','#5176AB'),('交叠区','#C94627')]):
  x=84+i*192;rect(x,276,x+26,292,color);label(x+38,284,name,22)
 shape=np.array(a.bounds).reshape(2,2)
 cx=np.mean(shape[:,0])-.53;cy=np.mean(shape[:,1])
 half=close/2;h=close*228/744
 cutpanel(a,b,z,(80,320,760,321),(cx,cy),np.ptp(shape[:,1])*760/321*1.07,1.,'1 m',True,(center[0]-half,center[1]-h,close,2*h))
 label(80,681,'调整前',23,ink,True);label(469,681,'调整后',23,ink,True)
 cutpanel(a,b,z,(80,708,372,228),center,close,.1,'10 cm',True)
 cutpanel(c,b,z,(469,708,372,228),center,close,.1,'10 cm',False)
 label(930,230,'每个树冠额外减去的体积',28,ink,True)
 label(930,283,'场景',21,muted);label(1104,283,'树冠 / 建筑',21,muted);label(1475,283,'减量 (m³)',21,muted,False,'rm');label(1718,283,'单冠保留率',21,muted,False,'rm')
 line(932,310,1718,310)
 for i,(key,v)in enumerate(changed):
  y=345+58*i
  s,k=key.split('/');n=','.join(v['replacements'])
  if not i:rect(924,y-25,1724,y+25,'#EDF6F2')
  label(930,y,title.get(s,s),23,ink,i==0);label(1104,y,k+' / '+n,22,ink,i==0)
  label(1475,y,f"{v['removed_m3']:.6f}",22,ink,False,'rm')
  label(1718,y,f"{v['retained_fraction']*100:.5f}%",22,teal,True,'rm')
 line(930,799,1718,799)
 label(930,842,'实际交叠体积',22,muted);label(1302,842,'数值缓冲额外减量',22,muted)
 label(930,910,f"{summary['overlap_m3']:.6f} m³",34,ink,True);label(1302,910,f"{summary['additional_buffer_m3']:.6f} m³",34,clay,True)
 label(52,1010,'剖面取相对减量最大的树冠，在 78 个平行剖面中选取交叠面积最大的一个。红色显示几何交叠，红框为放大范围。',22,muted)
 label(52,1056,'体积来自模型三角网，树冠为推断包络。8 对中最小间隙为 7.62 微米，图上无法辨认，已在 Blender 重开后复核。',22,muted)
 img.resize((W,H),Image.Resampling.LANCZOS).save(saved)
if __name__=='__main__':render('dual03_min',E/'qa/dual_clearance.png')
