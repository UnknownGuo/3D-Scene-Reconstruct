function redraw(){
 const region=$('#tracearea').value,m=Number($('#traceshape').value),cut=Number($('#tracecut').value),dots=$('#dots').getAttribute('aria-pressed')==='true'
 const passes=id=>region==='all'||String(id)===region||region==='both'&&(id===5||id===6)
 for(let side=0;side<2;side++){
    let el=$('#trace'+side),i=el.value,r=cloud.frames[i],img=el.parentNode.querySelector('img'),overlay=el.parentNode.querySelector('canvas')
    img.src='assets/hall-'+i+'-rgb.png';img.alt=r.id+' · 仅作定量投影诊断'
    overlay.width=r.width;overlay.height=r.height;overlay.style.visibility=dots?'visible':'hidden'
    let ctx=overlay.getContext('2d');ctx.lineWidth=1.2;ctx.strokeStyle='#133346ca'
    let n=0
    for(let p of r.points){
        if(!passes(p[2])||Math.abs(p[m])<cut)continue
        n++;ctx.fillStyle=p[m]>0?'#ff4778':'#20eaf6'
        ctx.beginPath();ctx.arc(p[0]+.5,p[1]+.5,3.7,0,Math.PI*2);ctx.fill();ctx.stroke()
    }
    let total=r.counts.reduce((acc,w,id)=>passes(id)?acc+w:acc,0)
    $('#caption'+side).textContent='当前视角可核对 '+count(total)+' 格，其中 '+count(n)+' 格超过所选高差。'
 }
 const threshold=[30,50,70,80][cut-1],pair=cloud.summary.major[threshold]
 $('#dots').textContent=dots?'隐藏投影点':'显示投影点'
 $('#traceNumbers').textContent='第 6 跨全量 '+count(cloud.summary.all)+' 格中，高差超过 '+threshold+' 厘米的有 '+count(pair[0])+' 格。叠加候选后为 '+count(pair[1])+' 格。'
}
$('#trace0').value='3';$('#trace1').value='4'
all('.trace select').forEach(el=>el.addEventListener('change',redraw))
$('#dots').onclick=()=>{$('#dots').setAttribute('aria-pressed',String($('#dots').getAttribute('aria-pressed')!=='true'));redraw()}
redraw()
