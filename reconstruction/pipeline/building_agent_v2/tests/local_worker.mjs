// Local Pi provider stub. Never use the network. Exercises real worker, gate and image transport.
import {ModelRuntime} from '@earendil-works/pi-coding-agent'
import {createAssistantMessageEventStream} from '@earendil-works/pi-ai'
import fs from 'node:fs'
import assert from 'node:assert/strict'
let n=0
const checks=[]
ModelRuntime.prototype.streamSimple=function(m,ctx){
 const s=createAssistantMessageEventStream()
 let input
 const count=ctx.messages.flatMap(x=>x.content).filter(x=>x.type==='image').length
 const msg=ctx.messages.at(-1)
 if(n)checks.push([n,count,msg.role,msg.isError===true])
 n++
 if(n===1)input={action:'survey',note:'offline survey'}
 if(n===2){
   const frame=JSON.parse(msg.content[0].text).contact_frames[0]
   input={action:'photo',note:'offline whole frame',mode:'raw',view:frame}
 }
 if(n===3)input={action:'plan',note:'offline image retention test'}
 if(n===4){fs.writeFileSync('pause','');input={action:'inspect',note:'offline history'}}
 const message={role:'assistant',api:m.api,provider:m.provider,model:m.id,usage:{input:1,output:1},
   content:[{type:'toolCall',id:'t'+n,name:'building',arguments:input}],stopReason:'toolUse',timestamp:Date.now()}
 s.push({type:'done',reason:'toolUse',message})
 return s
}
const j=process.argv[2]
if(!j.startsWith('test_'))throw Error()
process.on('beforeExit',()=>{
 assert.deepEqual(checks,[[1,1,'toolResult',false],[2,1,'toolResult',false],[3,0,'toolResult',false]])
 assert.equal(JSON.parse(fs.readFileSync('state.json')).state,'paused')
 console.log('PASS tool return / raw framing / image retention / pause')
})
await import('../src/worker.mjs')
