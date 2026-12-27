const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)]
const fmt=n=>n.toLocaleString('zh-CN')
let site=sites.find(s=>s.key==='village_farm')||sites[0],layer=0,subject=examples[0]
function active(id,k){$$(id+' button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===String(k))))}
function openSite(){
 active('#sites',site.key);active('#views',layer)
 const img=$('#terrain');img.src=site.img[layer];img.alt=site.name+' · '+site.labels[layer];$('#zoom').href=img.src
 $('#siteTitle').textContent=site.name
 $('#desc').textContent=site.labels[layer]+'。点击图片可查看原尺寸。'
 $('#nums').innerHTML=site.metrics.map(([k,n])=>'<dt>'+k+'</dt><dd class="num">'+fmt(n)+'</dd>').join('')
 $('#share').innerHTML=site.fractions.map((n,i)=>'<i style="width:'+100*n+'%;--tone:'+colors[i]+'"></i>').join('')
 $('#legend').innerHTML=site.fractions.map((n,i)=>'<span class="dot" style="--tone:'+colors[i]+'">'+levels[i]+' '+(n*100).toFixed(1)+'%</span>').join('')
 $('#remark').textContent=site.note
}
function openSubject(){
 active('#subjects',subject.id)
 $('#old').src=subject.before;$('#new').src=subject.after;$('#old').alt=subject.title+'第一阶段';$('#new').alt=subject.title+'第二阶段'
 $('#subjectTitle').textContent=subject.title;$('#detail').textContent=subject.note
 $('#comparea').href=subject.before;$('#compareb').href=subject.after
 shift(47)
}
function shift(n){$('#change').value=n;$('.slide').style.setProperty('--pos',n+'%');$('#change').setAttribute('aria-valuetext','第一阶段占左侧 '+n+'%')}
function clickGroup(sel,fn){$(sel).addEventListener('click',e=>{const t=e.target.closest('button');if(t)fn(t.value)})}
clickGroup('#sites',k=>{site=sites.find(s=>s.key===k);openSite()});clickGroup('#views',k=>{layer=Number(k);openSite()})
clickGroup('#subjects',k=>{subject=examples.find(s=>s.id===k);openSubject()})
$('#change').addEventListener('input',e=>shift(e.target.value))
$('#controls').addEventListener('click',e=>{const b=e.target.closest('button');if(b)shift(+b.value)})
openSite();openSubject()
if($('#filter')){$('#filter').addEventListener('input',e=>{let n=0;const q=e.target.value.trim().toUpperCase();$$('#ledger tbody tr').forEach(row=>{row.hidden=!row.innerText.toUpperCase().includes(q)&&!row.textContent.toUpperCase().includes(q);if(!row.hidden)n++});$('#found').textContent=n+' 栋'})}
