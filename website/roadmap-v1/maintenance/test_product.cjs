const {chromium}=require('playwright-core'),p=require('node:path'),{pathToFileURL}=require('node:url'),assert=require('node:assert/strict');
(async()=>{
const b=await chromium.launch({channel:"chrome",headless:true,args:['--disable-gpu','--disable-background-networking']});
try{
const url=process.argv[2]||pathToFileURL(p.resolve("site/dist/index.html")).href;
const root=process.env.T||'/tmp'
for(const width of [1380,390,1024,320]){
 const errors=[],req=[];
 const t=await b.newPage({viewport:{width,height:width>=960?836:798}});
 t.setDefaultTimeout(6500);t.on("pageerror",e=>errors.push(String(e))); t.on('request',r=>req.push(r.url().split('/').pop()));
 await t.goto(url,{timeout:25000});await t.waitForTimeout(180);
 console.log(width,await t.title(),req.slice(0,4),errors,await t.evaluate(()=>[document.documentElement.scrollWidth,document.body.scrollHeight,document.querySelectorAll('#treeSvg [data-id]').length]))
 await t.screenshot({path:root+'/plan'+width+'.png'});
 if(errors.length)throw Error(errors.join(';'));
 const go=async(id)=>{await t.locator((width>960?'#treeSvg [data-id="':'#mobileIndex [data-go="')+id+'"]').first().click()};
 await go('P2B');
 if(width===1380)await t.screenshot({path:root+'/branch.png'});
 await t.locator('#articleWrap [data-go="P2B-1"]').first().click()
 await t.screenshot({path:root+'/step'+width+'.png'});
 assert((await t.locator('.article-title').innerText()).includes('分栋'));
 await t.click('#switchTree');assert.equal(await t.title(),'三维重建 · 技术预研');
 await t.click('#switchTree');await t.click('#reportToggleBtn')
 assert.equal(await t.locator('.report-sec:visible').count(),43)
 await t.click('#reportToggleBtn')
 if(width>960){await t.locator('.plan-links [data-go=P4A]').click();assert.equal(await t.locator('#articleWrap table').count(),1);}
 await t.goto(url+'#node=D-09&item=C47');await t.locator('.surf-read').waitFor();assert((await t.locator('.surf-read').innerText()).includes('113,375'));assert.deepEqual(errors,[])
 await t.close()
}
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
