const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert').strict
const base=process.env.HOME+'/.npm/_npx/'
const pw=require(fs.readdirSync(base).map(p=>base+p+'/node_modules/playwright-core').find(p=>fs.existsSync(p+'/package.json')))
;(async()=>{
 const doc=path.resolve(process.argv[2]),out=path.resolve(process.argv[3])
 fs.mkdirSync(out,{recursive:true})
 const browser=await pw.chromium.launch({headless:true,executablePath:'/usr/bin/google-chrome',args:['--disable-gpu']})
 try{
 const results=[]
 for(const w of [320,390,720,1280]){
  const p=await browser.newPage({viewport:{width:w,height:950}})
  let issues=[]
  p.on('pageerror',e=>issues.push(String(e)))
  p.on('requestfailed',r=>issues.push(r.url()))
  await p.goto(pathToFileURL(doc).href)
  await p.evaluate(async()=>{
    for(const s of [...sites.flatMap(x=>x.img),...examples.flatMap(x=>[x.before,x.after])]){let im=new Image();im.src=s;await im.decode();if(!im.naturalWidth)throw Error(s)}
  })
  let checks=await p.evaluate(async()=>{
    const width=()=>document.documentElement.scrollWidth
    let sizes=[width()],clicks=0,broken=[]
    for(const s of document.querySelectorAll('#sites button')){
      s.click();clicks++
      for(const l of document.querySelectorAll('#views button')){
        l.click();clicks++;await document.querySelector('#terrain').decode()
        if(document.querySelector('#terrain').src!==document.querySelector('#zoom').href)throw Error('image target')
        sizes.push(width())
      }
    }
    for(const u of document.querySelectorAll('#subjects button')){
      u.click();clicks++
      await Promise.all([...document.querySelectorAll('.slide img')].map(i=>i.decode()))
      for(const t of document.querySelectorAll('#controls button')){
        t.click();clicks++
        if(document.querySelector('#change').value!==t.value)throw Error('slider input')
        sizes.push(width())
      }
    }
    for(const a of document.querySelectorAll('a[href^="#"]')) if(!document.getElementById(a.hash.substring(1)))broken.push(a.hash)
    for(const s of document.querySelectorAll('details'))s.open=true
    const input=document.querySelector('#filter')
    if(input){input.value='B045';input.dispatchEvent(new Event('input'));if(!document.querySelector('#ledger tbody tr:not([hidden])'))throw Error('search');input.value='';input.dispatchEvent(new Event('input'))}
    sizes.push(width())
    return {clicks,overflow:Math.max(...sizes)-innerWidth,broken,images:sites.map(x=>x.img).flat().length+examples.length*2}
  })
  assert.equal(checks.overflow,0);assert.deepEqual(checks.broken,[]);assert.deepEqual(issues,[])
  await p.reload();await p.evaluate(()=>Promise.all([...document.images].map(e=>e.decode())))
  if(w===390||w===1280)await p.screenshot({path:out+'/view'+w+'.png',fullPage:true})
  results.push({w,...checks,issues})
  await p.close()
 }
 fs.writeFileSync(out+'/test.json',JSON.stringify(results,null,2));console.log(results)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
