module.exports=async(tab,width,need)=>{
 const fs=require('fs');
 const count=async n=>need(await tab.locator('#listing tbody tr').count()===n,'wrong cohort '+n);
 await count(180);
 if(width>1000){
 const ids=await tab.evaluate(()=>rows.flatMap(r=>[r.site+'-'+r.id+'-rgb.jpg',...(r.applied?['p2-'+r.site+'-'+r.id+'-11.png','p2-'+r.site+'-'+r.id+'-13.png']:[r.site+'-'+r.id+'-frozen.jpg'])]));
 for(const id of ids)need(fs.existsSync('docs/assets/'+id),'missing '+id);
 console.log('all on-demand figures',ids.length)
 }
 for(const [key,n] of [['change',7],['with',15],['without',23],['missing',2],['neighbour',4]]){await tab.selectOption('#sub',key);await count(n)}
 await tab.click('#clear');await tab.fill('#query','B070');await tab.selectOption('#sub','change');await count(1);
 await tab.locator('#listing .flat').click();
 need((await tab.locator('#detail').innerText()).includes('94.98%'),'B070 gain');
 await tab.selectOption('#role','primary');await tab.fill('#query','村庄');await count(3);
 await tab.click('#clear');await tab.fill('#query','Plymouth B020');await count(1);
 need((await tab.locator('#detail').innerText()).includes('B089'),'B020 neighbour veto');
 await tab.click('#clear');await count(180);
}
