"""Local, offline report components. No script or data loaded from a web service."""
from foundation import *
import html
W=Path(os.environ['W']);DOC=W/'docs';ASSETS=DOC/'assets'
SITES=dict(industrial='工业区',plymouth='Plymouth',village_farm='村庄',vineyard='葡萄园',b_block='B 地块',reservoir='水库',all='全部')
STYLE="""
:root{--paper:#f5f5ef;--ink:#142f34;--sub:#526767;--faint:#d5dfda;--teal:#00645f;--alert:#984722;--bg:white;--display:'Songti SC','STSong','Noto Serif CJK SC',Georgia,serif}
*{box-sizing:border-box}html{scroll-padding:62px}body{background:var(--paper);color:var(--ink);font:16px/1.75 -apple-system,BlinkMacSystemFont,'PingFang SC','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums;margin:0}
main{width:min(1160px,92vw);margin:0 auto;padding-bottom:4em}nav,footer,aside,.tools,.spread{display:flex;align-items:center;justify-content:space-between;gap:10px 20px;flex-wrap:wrap}
nav,footer{font-size:14px;color:var(--sub);padding:18px 0;border-bottom:1px solid #a6bdb7}aside{position:sticky;top:0;background:var(--paper);z-index:4;border-block:1px solid #a6bdb7;padding:10px 0;font-size:14px}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:4px}nav a,aside a{text-decoration:none}a:hover,button:hover{color:#853809;text-decoration:underline}
h1,h2,h3,h4,p,figure{margin:0}h1,h2{font-family:var(--display);font-weight:700;line-height:1.3;letter-spacing:-.028em;text-wrap:balance}h1{font-size:clamp(34px,4.65vw,60px);margin:.2em 0 .35em}
h2{font-size:clamp(24px,3vw,34px);margin:.14em 0 16px}h3{font-size:20px;line-height:1.45;margin:22px 0 10px}h4{font-size:16px;margin:10px 0 6px}p{text-wrap:pretty;max-width:90ch;margin:8px 0 14px}strong,.up{color:var(--teal)}b,.down{color:var(--alert)}em{font-style:normal;font-weight:600}header{padding:42px 0 28px}header p{font-size:18px;max-width:84ch}
.tag,.number{font-weight:640;font-size:13px;color:var(--teal);letter-spacing:.12em}
section{padding:34px 0 37px;border-bottom:1px solid #acc3bd}article{padding:18px 0 9px;border-top:1px solid var(--faint)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:8px 25px;margin:20px 0 0}.stats>div{padding:10px 0;border-top:2px solid var(--teal);color:var(--sub);font-size:13px}.stats span{display:block;font:bold 36px/1.4 Georgia,serif;letter-spacing:-.03em;color:var(--ink)}
small,.note,figcaption,footer{font-size:13px;color:var(--sub);line-height:1.7}figcaption{margin:7px 0 0}.callout{border-left:4px solid #b76433;padding:12px 20px;background:#f4e9db;color:#61351d;margin:17px 0 8px;max-width:none}
.cols,.pair,.triptych,.quad{display:grid;gap:16px;margin:14px 0 20px;align-items:start}.cols{grid-template-columns:1.04fr 1fr;gap:28px}.pair{grid-template-columns:repeat(2,minmax(0,1fr))}.triptych{grid-template-columns:repeat(3,minmax(0,1fr))}.quad{grid-template-columns:repeat(4,minmax(0,1fr))}.cols>*{min-width:0}
img{display:block;max-width:100%;width:100%;object-fit:contain;background:#ecf1f1}.triptych img,.pair img,.quad img{height:clamp(165px,19vw,260px)}.quad img{height:clamp(150px,16vw,210px)}
figure>a{display:block}figure>a img{cursor:zoom-in}figure>a:hover img{outline:1px solid var(--teal)}section>figure{margin:16px 0}.chart img{background:white;max-height:520px}
.scroll{overflow-x:auto;margin:12px 0 16px;border-top:1px solid #7ba09b;border-bottom:1px solid #b7c9c4}
table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.48;white-space:nowrap}th,td{padding:10px 13px;text-align:right;border-bottom:1px solid var(--faint);font-weight:400}th,thead{color:#385657;background:#e5ebe6;font-weight:530}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#e0eeea}tr:last-child td{border-bottom:0}tr.focus{background:#d8ebe5;color:#094a45}tr.focus td{font-weight:630}
.tools{justify-content:flex-start;gap:9px;margin:12px 0}.tools .note{margin-left:auto}select,input,button,.cta{font:inherit;font-size:14px;padding:7px 12px;color:var(--ink);background:#fbfbf7;border:1px solid #99b2ac;border-radius:5px;max-width:100%}button,select,.cta{cursor:pointer}button.active,.cta{background:var(--teal);border-color:var(--teal);color:white;text-decoration:none}.cta:hover{color:white}
button.flat{padding:0;background:none;color:var(--teal);border:none;text-align:left;text-decoration:underline;text-underline-offset:3px}.mini{font-size:13px;padding:5px 8px}input{min-width:140px}
.paper{background:white;border:1px solid var(--faint);padding:20px 24px;margin:20px 0 15px}.paper h3{margin-top:0}details{border-top:1px solid var(--faint);margin-top:14px;padding-top:12px}
summary{cursor:pointer;color:var(--teal);font-weight:570}.boxlist{max-height:470px;overflow:auto;overscroll-behavior:auto}.boxlist thead th{position:sticky;top:0;z-index:1}.boxlist tbody tr{cursor:pointer}.boxlist table{font-size:13px}
code{font:13px/1.6 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere;white-space:normal}pre{background:#e8eee8;padding:12px;white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,Menlo,monospace}.muted{color:var(--sub)}
ul,ol{padding-left:1.35em;margin:12px 0 14px}li{margin-bottom:8px}hr{border:0;border-top:1px solid var(--faint);margin:24px 0}
@media(max-width:760px){body{font-size:15px}.cols{display:block}.quad,.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.triptych{gap:8px}.triptych img{height:28vw}.tools{gap:7px}.paper{padding:13px}header,section{padding:23px 0}.stats span{font-size:30px}header p{font-size:16px}aside{position:static;gap:5px 13px;justify-content:start}.pair img{height:36vw}th,td{padding:8px 9px}.boxlist{max-height:365px}.tools .note{margin-left:0}figcaption{font-size:12px}}
@media print{body{background:white}main{width:100%}nav,aside,.tools,button{display:none}.boxlist{max-height:none}figure,.paper,tr{break-inside:avoid}}
"""
def esc(z):return html.escape(str(z))
def js(q):return json.dumps(clean(q),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
def head(title,stage,links,home='index.html'):
    t='建筑自主纠错与跨场景验证'
    breadcrumb='<a href="'+home+'">← 返回总览</a>'if home else '三维重建研究记录'
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+' · '+t+'</title><style>'+STYLE+'</style></head><body><main><nav>'+breadcrumb+'<span>'+t+'　 /　'+stage+'</span><span>内部开发版　·　2026.12.26</span></nav>'+links
def nav(links):return '<aside>'+''.join('<a href="#'+k+'">'+v+'</a>'for k,v in links)+'</aside>'
def chart(path,cap='',label='',cls=''):
    safe=esc('assets/'+path)
    return '<figure class="'+cls+'"><a target="_blank" href="'+safe+'"><img loading="lazy" alt="'+esc(label or cap)+'" src="'+safe+'"></a><figcaption>'+cap+'</figcaption></figure>'
def numbers(data):
    return '<div class="stats">'+''.join('<div><span>'+str(k)+'</span>'+v+'</div>'for k,v in data)+'</div>'
def grid(head,rows,focus=()):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(v)+'</th>'for v in head)+'</tr></thead><tbody>'+''.join(('<tr class="focus">' if i in focus else '<tr>')+''.join('<td>'+str(w)+'</td>'for w in r)+'</tr>'for i,r in enumerate(rows))+'</tbody></table></div>'
def footer(label):
    return '<footer><span>'+label+'</span><a href="#top">返回页首 ↑</a></footer></main></body></html>'
def pct(a):return f'{a:.2f}%'if a is not None else '—'
def cm(a):return f'{100*a:.2f}'if a is not None else '—'
def sameviews(tag,pref,caption=''):
    return '<div class="triptych">'+chart(tag+'-rgb.jpg','登记机位原图裁片')+chart(tag+'-before.png','上轮固定轮廓试算')+chart(tag+'-new.png',pref)+'</div><p class="note">'+caption+'</p>'
