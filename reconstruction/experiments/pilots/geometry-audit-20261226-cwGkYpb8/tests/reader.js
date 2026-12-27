// Offline integration check on a private tab using local development assets only.
const fs=require('fs'),path=require('path'),{pathToFileURL,fileURLToPath}=require('url');
const base=process.env.HOME+'/.npm/_npx/';
const playwright=require(fs.readdirSync(base).map(p=>base+p+'/node_modules/playwright-core').find(p=>fs.existsSync(p+'/package.json')));
function need(ok,why){if(!ok)throw Error(why)}
const caseid=process.argv[2]||'roofs';
(async()=>{
 const browser=await playwright.chromium.launch({headless:true,executablePath:'/usr/bin/google-chrome'});
 try{
 const reports=[];
 for(const width of [1360,393]){
 const tab=await browser.newPage({viewport:{width,height:width>700?930:860},offline:true});
 const errors=[];tab.on('pageerror',e=>errors.push(String(e)));tab.on('requestfailed',r=>{if(r.failure().errorText!=='net::ERR_ABORTED')errors.push(r.url())});
 const uri=pathToFileURL(path.resolve('docs/'+caseid+'.html')).href;
 await tab.goto(uri,{waitUntil:'load'});
 const links=await tab.locator('a[href]').evaluateAll(a=>a.map(e=>e.href));
 for(let url of links){
  if(url.startsWith(uri+'#')){need(await tab.locator('#'+url.split('#')[1]).count(),url);continue}
  if(url.startsWith('file://'))need(fs.existsSync(fileURLToPath(url)),url);
 }
 const expect=async q=>need(await tab.locator('#listing tbody tr').count()===q,q+' rows');
 if(caseid==='roofs'){
 await expect(180);
 need((await tab.locator('#sums').innerText()).includes('81.55%'),'primary score');
 await tab.selectOption('#role','primary');await tab.selectOption('#cut','80');await tab.selectOption('#where','industrial');
 need((await tab.locator('#sums').innerText()).includes('10 / 10'),'group change');
 await tab.selectOption('#role','review');await tab.selectOption('#cut','30');await tab.selectOption('#where','all');
 for(const [filter,n] of [['new',83],['11',29],['bad',3],['lost',14],['none',108],['missing',2],['high',38]]){
  await tab.selectOption('#filter',filter);await expect(n)
 }
 await tab.click('#clear');await tab.fill('#query','B014');await tab.selectOption('#site','plymouth');await expect(1);
 await tab.locator('#listing .flat').click();
 need((await tab.locator('#detail').innerText()).includes('10.53'),'B014 folds');
 await tab.locator('#detail').screenshot({path:'logs/QA-detail-'+width+'.png'});
 await tab.click('#clear');await tab.fill('#query','不存在');await expect(0);await tab.click('#clear');await expect(180);
 if(width>1000){
 const urls=await tab.evaluate(()=>buildings.flatMap(r=>['rgb.jpg','frozen.jpg','before.png',...(!r.new_p90?[]:['new.png'])].map(x=>'assets/'+tag(r)+'-'+x)));
 for(const u of urls)need(fs.existsSync(path.resolve('docs',u)),u);
 console.log('referenced-cases',urls.length)
 }
 }
 if(caseid==='topology'&&fs.existsSync('tests/topology_ui.js'))await require('./topology_ui.js')(tab,width,need);
 if(caseid==='unseen'&&fs.existsSync('tests/unseen_ui.js'))await require('./unseen_ui.js')(tab,width,need);
 await tab.evaluate(async()=>{window.scrollTo(0,0);await Promise.all(Array.from(document.images).map(im=>{im.loading='eager';return im.decode()}))});
 const overflow=await tab.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
 need(overflow<=1,'horizontal overflow '+overflow+' at '+width);
 await tab.screenshot({path:'logs/QA-'+caseid+'-'+width+'.png'});
 need(errors.length===0,JSON.stringify(errors));
 reports.push({width,links:links.length,errors,overflow});
 await tab.close();
 }
 console.log(caseid,reports)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
