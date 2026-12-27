"""Derived engineering charts. No image or photograph inputs."""
from sources import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from sampler import Terrain
S=os.environ['SITES'].split();names=['B 区','村庄农田','水库','全 A 区','普利茅斯','工业区','葡萄园']
INK='#18324A';MUTED='#486276';TEAL='#047F75';BLUE='#2673BB';RED='#AE4621';GRID='#D9E3EC';GOLD='#CB862C'
@lru_cache(None)
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold'if b else 'Regular')+'.ttc',n,index=2)
def page(w,h):
    im=Image.new('RGB',(w,h),'white');dr=ImageDraw.Draw(im)
    def text(x,y,msg,n=26,c=INK,b=False,anchor='lm'):dr.text((x,y),str(msg),fill=c,font=font(n,b),anchor=anchor)
    return im,dr,text
def height():
    im,g,T=page(1760,1050)
    T(60,59,'七景地形回测   |   整体与编辑区表现',42,INK,True)
    T(60,120,'4h 锁定面，原域半米格。纵横断面与 3 m、6 m 方洞分别留出，合并展示硬地的绝对误差 P90。',25,MUTED)
    q=load(QA/'terrain_summary.json');A=q['vertical_checks']
    g.line((60,159,1700,159),fill=GRID,width=2)
    T(60,204,'各景整体',30,INK,True)
    for x,label,col in [(360,'断面',TEAL),(510,'方洞',BLUE),(660,'30 cm 开发参考线',RED)]:
        g.rectangle((x,193,x+26,214),fill=col);T(x+37,204,label,23,MUTED)
    for i in range(0,36,5):
        x=220+21*i;g.line((x,258,x,809),fill=RED if i==30 else GRID,width=3 if i==30 else 1);T(x,841,str(i),21,MUTED,False,'mm')
    for i,(s,name) in enumerate(zip(S,names)):
        y=284+i*81;T(62,y+3,name,26)
        for j,(key,c) in enumerate([('profile',TEAL),('hole',BLUE)]):
            v=A[s]['hard'][key]['clean']['conditioned']['p90_m']*100
            cy=y-10+j*28;g.rounded_rectangle((220,cy-9,220+21*v,cy+9),3,fill=c)
            T(231+21*v,cy,f'{v:.1f}',21,c,True)
    T(974,841,'厘米',20,MUTED)
    g.rounded_rectangle((1060,193,1700,866),20,fill='#F2F6F9')
    T(1100,242,'编辑格周围的方洞',29,INK,True)
    T(1100,294,'按方形窗口，每个方向向外 3.5 m',22,MUTED)
    B=A['pooled']['hard']['hole']
    for i,(label,val,col) in enumerate([('全部 63,362 次',B['clean']['conditioned'],BLUE),('附近 976 次，初版',B['clean_near_edits']['initial'],GOLD),('附近 976 次，4h',B['clean_near_edits']['conditioned'],RED)]):
        y=367+123*i
        T(1100,y,label,23);T(1650,y,f"{val['p90_m']*100:.2f} cm",26,col,True,'rm')
        g.rounded_rectangle((1100,y+31,1650,y+50),4,fill='#DDE6ED');g.rounded_rectangle((1100,y+31,1100+val['p90_m']*1100,y+50),4,fill=col)
        g.line((1430,y+22,1430,y+59),fill=INK,width=2)
    T(1100,759,'近编辑区有 200 次超过 30 cm。',24,RED,True)
    T(1100,810,'局部风险不能用全景均值代替。',23,MUTED)
    g.line((60,907,1700,907),fill=GRID,width=2)
    T(60,946,'七景 14 组硬地同时满足 P85 ≤ 25 cm、P90 ≤ 30 cm。来自同批建模数据，格间相关，不能作为独立外测。',23,INK)
    T(60,997,'仅统计剔除上游不稳和双层标识后的留出样本，扩边占位面未加入分母。回测采用已冻结外圈约束。',23,MUTED)
    im.save(QA/'height4h.png')
def receiver():
    im,g,T=page(1760,1110)
    T(58,64,'两米净空   |   A 区残余风险集中在高低断差处',41,INK,True)
    T(60,122,'用已有多视深度检查假设接收点。几何高差、穿透支持、实际误挡分开判断。',25,MUTED)
    q=load(QA/'terrain_summary.json');records=q['rejected_trial']['a_full']['test']['observations']
    t=Terrain('a_full',O/'final4h/out')
    x0,x1,y0,y1=164,173,-72,-63
    scale=79;L=134;top=205
    XY=lambda x,y:(L+(x-x0)*scale,top+(y1-y)*scale)
    colors=['#D5F3F1','#A9D8D9','#6CA2AC','#406D83','#23495F']
    for i in range(18):
        for j in range(18):
            xx=x0+i/2;yy=y0+j/2
            z=float(t([xx+.25,yy+.25]));c=colors[int(np.clip(np.floor(-z),0,4))]
            g.rectangle((*XY(xx,yy+.5),*XY(xx+.5,yy)),fill=c,outline='white',width=1)
    for x in range(164,174):T(XY(x,y0)[0],950,str(x),20,MUTED,False,'mm')
    for y in range(-72,-62):T(118,XY(x0,y)[1],str(y),20,MUTED,False,'rm')
    T(130,176,'Y（米）',19,MUTED);T(842,979,'X（米）',19,MUTED,False,'rm')
    for k in range(5):
        x=L+135*k;g.rectangle((x,985,x+28,1008),fill=colors[k]);T(x+36,997,['> −1','−2 ~ −1','−3 ~ −2','−4 ~ −3','≤ −4'][k],18,INK)
    T(489,175,'格心高程分层（米）',20,MUTED,False,'mm')
    for row in sorted(records,key=lambda a:a['upper_free']):
        x,y=XY(*row['endpoint'][:2]);d=9 if row['upper_free']else 7
        g.ellipse((x-d,y-d,x+d,y+d),fill='#D7451A' if row['upper_free']else'#FFC14E',outline=INK,width=2)
    g.line((916,179,916,1006),fill=GRID,width=2)
    T(975,213,'七景估计非水早交',28,INK,True)
    T(1660,213,'68,655 条',31,INK,True,'rm')
    lines=[('端点有异向支持和近层，同 XY 超高 > 25 cm','16,408 条'),('同 XY 超高 > 2 m','205 条 / 156 格'),('假设接收点有强自由空间证据','19 条 / 9 格'),('上方地表本身也有强穿透证据','6 条 / 5 格')]
    for i,(msg,n)in enumerate(lines):
        y=301+i*91;T(975,y,msg,22,MUTED);T(1660,y+34,n,26,RED if i>=2 else BLUE,True,'rm')
    for x,c,label in [(979,'#FFC14E','接收点强自由'),(1270,'#D7451A','地形也有强穿透支持')]:
        g.ellipse((x,663,x+20,683),fill=c,outline=INK,width=2);T(x+31,673,label,22)
    g.rounded_rectangle((960,728,1700,990),20,fill='#FEF2EC')
    T(990,776,'五格试降未采用',28,RED,True)
    T(990,833,'6 条的同 XY 超高均降到 2 m 之内。',24)
    T(990,885,'仍有 4 条沿原视线早交，2 条弱命中转为强票。',23)
    T(990,938,'15 个上层近水平点新出现超过 2 m 的垂差。',23)
    T(60,1064,'图中 19 个端点可能重叠。地面由同源观测推断，未测接收机位置。后方净空仍有未消解风险。',23,MUTED)
    im.save(QA/'receiver4h.png')
if __name__=='__main__':height();receiver()
