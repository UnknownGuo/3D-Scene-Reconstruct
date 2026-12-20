import test from 'node:test'
import assert from 'node:assert/strict'
import {choose} from '../tools/decision.mjs'
const row=rev=>({rev,pictures:[['a','photo'],['b','render']]})
const input={target:'sample/job:B001',plan:'test',candidates:[row('r002'),row('r007')]}
const result=(rev='r002',stopReason='toolUse',double=false)=>{
    const tool={type:'toolCall',name:'decide',arguments:{rev,note:'充分记录选择的依据，推断与尚未解决的问题。'}}
    return {content:double?[tool,tool]:[tool],stopReason,usage:{output:87}}
}
const run=(out)=>choose(input,x=>({type:'image',data:x}),async ctx=>{
    assert.equal(ctx.tools.length,1)
    assert.deepEqual(ctx.tools[0].parameters.properties.rev.enum,['base','r002','r007'])
    assert.equal(ctx.messages[0].content.filter(x=>x.type==='image').length,4)
    return out
})
test('old version, current, keep original',async()=>{
   for (const rev of ['r002','r007','base']){
      const x=await run(result(rev));assert.equal(x.ok,true);assert.equal(x.rev,rev);assert.equal(x.usage.output,87)
   }
})
test('unknown, truncated or multiple choices have no side effects',async()=>{
  for (const response of [result('r004'),result('r002','length'),result('base','toolUse',true)]){
     const x=await run(response);assert.equal(x.ok,false);assert.equal(x.rev,null)
  }
})
