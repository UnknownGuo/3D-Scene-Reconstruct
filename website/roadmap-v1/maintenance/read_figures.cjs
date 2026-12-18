// Static, offline diagrams. Counts come from the matching sections of 进展章节.
// Run with node maintenance/read_figures.cjs from docs.
const fs=require("node:fs");
const ink="#15324a",dim="#526981",blue="#2765ae",teal="#07796e",gold="#bb5c1b",gray="#8294a8",pale="#e7eef5",bg="#f6f9fc";
function write(id,h,desc,body){
 const svg=`<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${desc}" viewBox="0 0 620 ${h}">
<title>${desc}</title><rect width="620" height="${h}" fill="${bg}" rx="14"/>
<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" fill="${ink}">${body}</g></svg>\n`;
 fs.writeFileSync("assets/figures/fig_"+id+".svg",svg);
}
const t=(x,y,txt,size=19,color=ink,anchor="start",weight=500)=>`<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${anchor}" font-weight="${weight}">${txt}</text>\n`;
const title=txt=>t(24,38,txt,22,ink,"start",650);
const box=(x,y,w,h,fill,r=4)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}"/>\n`;
const path=(d,color,width=2,fill="none",dotted=false)=>`<path d="${d}" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" fill="${fill}" ${dotted?'stroke-dasharray="5 4"':''}/>\n`;
const dot=(x,y,r,c)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>\n`;
const mid=(x,y,txt,color=ink,size=18)=>t(x,y,txt,size,color,"middle",600);
function bars(id,txt,data,max,opts={}){
 const x=opts.x||120,w=opts.w||360,dh=opts.step||46;
 write(id,61+data.length*dh,txt,title(txt)+data.map(([name,val,tag,c],i)=>{
  const y=75+i*dh;
  return t(24,y+5,name,18)+box(x,y-11,w,20,pale)+box(x,y-11,w*val/max,20,c||blue)+t(595,y+5,tag,18,c||blue,"end",600)
 }).join(""));
}
function stack(id,txt,groups,notes){
 let x=24;const total=groups.reduce((a,[,n])=>a+n,0);
 write(id,notes?190:155,txt,title(txt)+groups.map(([label,n,color,tag],i)=>{
  const w=n/total*572,left=x,at=24+i*572/groups.length;
  x+=w;
  return box(left,62,w,32,color,0)+box(at,118,13,13,color,3)+t(at+21,131,label+" "+(tag||n.toLocaleString("en-US")),18)
 }).join("")+(notes?t(24,168,notes,16,dim):""));
}
stack("use_split","A 区航拍照片的用途 · 1,451 张",[["训练",1175,blue,"1,175 张"],["验证",136,teal,"136 张"],["测试",140,gray,"140 张"]]);
bars("l1_directions","东侧样区 · 340 张近景的拍摄方向",[["北向",68,"68 张"],["南向",101,"101 张"],["西向",164,"164 张"],["东向",7,"7 张",gold]],164);
write("neighbor_rule",225,"估计深度时只在训练照片之间进行比较",title("估计深度时，另一次拍摄提供了什么？")+
box(23,64,126,72,"#dcecff")+box(238,64,127,72,"#dcecff")+mid(86,94,"训练照甲",blue)+mid(86,118,"估计深度",blue,16)+mid(301,94,"训练照乙",blue)+mid(301,118,"对照屋角",blue,16)+path("M160 99H227M218 92L227 99L218 106M169 92L160 99L169 106",blue,2.5)+path("M395 54V204",gray,1,"none",true)+box(414,64,182,40,"#d8eee9")+box(414,111,182,40,pale)+mid(505,91,"验证照 136 张",teal)+mid(505,138,"测试照 140 张",dim)+mid(194,187,"1,175 张训练照内互相选图",blue)+mid(505,187,"均不作邻图",dim));
write("depth_surface",258,"两次拍摄交会、三维采样和建网示意", title("一个屋角怎样成为表面的一部分？")+
path("M205 64V234M412 64V234",gray,1,"none",true)+
path("M44 87L116 158L169 87",blue,2.5)+path("M38 183L116 158L166 175L166 200M116 158V199",gray,2)+box(32,72,24,16,blue)+box(157,72,24,16,blue)+dot(116,158,6,teal)+
[[239,153],[260,147],[281,141],[302,135],[322,129],[342,138],[362,147],[381,156],[260,176],[281,169],[302,163],[322,157],[342,166],[362,175]].map(([x,y],i)=>path(`M${x} ${y}l${i%7<5?"-7 -23":"9 -21"}`,gray,1.8)+dot(x,y,4,blue)).join("")+
path("M444 148L526 123L584 149L584 186L526 160L444 185Z",blue,2,"#d6e8fa")+path("M444 148L526 160L526 123L584 186M526 160L584 149",blue,1.5)+mid(108,230,"两个角度看同一点")+mid(308,230,"采样点与朝向")+mid(515,230,"拟合三角面"));
stack("use_masks","1,175 张分类图分别来自哪里",[["东侧",435,blue,"435 张"],["水边",313,teal,"313 张"],["其他",427,gray,"427 张"]]);
bars("three_votes","与验证照片自动分类一致的比例",[["原始投票",63.58,"63.58%"],["检查屋顶后",62.37,"62.37%"],["七类成品",59.91,"59.91%",teal]],100,{x:150,w:330});
bars("raised_tags","标为地面却高出附近地面 3 米以上的三角面",[["铺装",108862,"108,862 面"],["草地",197639,"197,639 面",teal],["裸土",60267,"60,267 面",gold]],200000,{w:333});
stack("area_parts","全 A 区有效观测面积 · 492,380 平方米",[["核心",59964,gold,"59,964 平方米"],["外围",432416,blue,"432,416 平方米"]]);
bars("car_trial","历史小样 · 车模筛选过程",[["东侧参加筛选",75,"75 组"],["接地和碰撞合格",18,"18 组",teal],["轮廓超过要求",1,"1 组",gold],["水边参加筛选",59,"59 组"],["接地和碰撞合格",0,"0 组",teal]],75,{x:190,w:310});
write("car_visibility",217,"396 组车辆候选中 371 组可见，另外 25 组的原因",title("396 组车辆候选 · 从正上方能看见哪些？")+box(24,59,572,24,gray,3)+box(24,59,572*371/396,24,teal,3)+t(24,112,"有效区内可见 371 组",18,teal)+t(596,112,"无法定位 25 组",18,dim,"end")+path("M24 130H596","#d7e1ed",1)+mid(113,163,"21 组",blue,21)+mid(310,163,"2 组",blue,21)+mid(504,163,"2 组",blue,21)+mid(113,191,"有物体遮挡",dim,17)+mid(310,191,"只在范围外",dim,17)+mid(504,191,"格心没有碰到",dim,17));

// Top-down areas from L3-04. Bars use the effective area of each zone as denominator.
const areas=[["核心区",59964,[41077.25,12230.75,5959.25,696.75]],["外围",432416,[240947.5,73393.25,68279,49796.25]]];
const layers=[["照片支持",teal],["推断","#e1b442"],["未判定","#8494aa"],["没有网格","#ffffff"]];
write("area_support",242,"核心与外围的四类面积占比。照片直接支持的比例分别为 68.50% 和 55.72%。",
 title("从正上方看，有多少表面能得到照片支持？")+
 layers.map(([name,c],i)=>box(25+146*i,60,17,17,c,2)+
  (i===3?path("M463 60h17v17h-17z",gray,1):"")+t(50+i*146,75,name,19)).join("")+
 areas.map(([label,total,data],j)=>{
   if(data.reduce((a,b)=>a+b,0)!==total)throw Error("area mismatch");
   const y=99+j*72;
   let x=117;
   return t(24,y+29,label,21,ink,"start",650)+data.map((n,i)=>{
     const w=476*n/total,at=x;x+=w;
     return box(at,y,w,43,layers[i][1],0)+(i===0?mid(at+w/2,y+29,(100*n/total).toFixed(2)+"%","#fff",22):"");
   }).join("")+path("M117 "+y+"h476v43h-476z","#748699",1.1);
 }).join(""));
write("gap_guard",218,"轻量显示时保留洞口边界的原三角面，平面示意图",title("减少三角形时，怎样保留原来的空白？")+
 [0,1,2].map(i=>{
   const x=27+199*i;
   const surf=box(x,62,165,100,"#d2e5f6",0);
   const mesh=path("M"+x+" 62l165 100M"+(x+165)+" 62l-165 100M"+(x+82.5)+" 62v100M"+x+" 112h165",blue,1.5);
   const lines=path("M"+(x+42)+" 62v100M"+(x+124)+" 62v100M"+x+" 87h165M"+x+" 137h165M"+x+" 112l82.5 -50l82.5 50l-82.5 50z",blue,1.3);
   const hole="M"+(x+56)+" 99h54v26h-54z";
   return surf+mesh+(i===0?lines:"")+(i===1?path(hole,gold,2.6,"none",true):
     path(hole,i===0?blue:teal,2.5,"white"))+
     (i===2?path("M"+(x+56)+" 99l26.5 -37l27.5 37l55 13l-55 13l-27.5 37l-26.5 -37l-56 -13z",teal,1.8):"")+
     mid(x+82,197,["原来有空洞","简化后被遮住","保留洞口边界"][i],[ink,gold,teal][i],19);
 }).join(""));
write("window_pair",231,"用另一张照片独立估计的位置检查窗角配对，示意图",title("窗户相似时，先检查位置是否对得上")+
 [0,1].map(k=>{
   const x0=26+308*k, xc=x0+125;
   return box(x0,61,258,95,"#dce8f4")+[0,1,2].map(i=>box(x0+22+i*79,77,53,62,"white")+path("M"+(x0+48+i*79)+" 77v62M"+(x0+22+i*79)+" 104h53",gray,1.2)).join("")+
     dot(x0+101,77,6,teal)+dot(x0+(k?180:101),77,k?6:3,k?gold:ink)+
     (k?path("M"+(x0+111)+" 77h60m-7 -6l7 6l-7 6",gold,2):"")+
     mid(xc,188,["投回同一个窗角","偏到邻窗，需复查"][k],k?gold:teal,20);
 }).join("")+mid(310,218,"圆点表示同一位置从两个视角投回后的落点",dim,16));
bars("object_groups","东侧小样 · 哪些候选被单独保留",[["屋面候选",16,"16 组"],["独立建筑",14,"14 组",teal],["车辆候选",172,"172 组"],["独立车辆",115,"115 组",teal]],172,{x:136,w:350});

