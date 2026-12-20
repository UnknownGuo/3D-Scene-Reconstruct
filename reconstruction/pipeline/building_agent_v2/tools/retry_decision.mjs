// Reuse the exact selection context, tool schema and validation; no new instructions or evidence.
import fs from 'node:fs'
import path from 'node:path'
import assert from 'node:assert/strict'
import {choose} from './decision.mjs'
import {runtime,resolve,stream,redact} from '../src/provider.mjs'
async function main(){
 const dir=fs.realpathSync(process.cwd())
 const read=p=>JSON.parse(fs.readFileSync(p))
 const input=read('closing/input.json'),pref=read('selection-retry/model.json')
 const reg=await runtime(),m=resolve(reg,pref)
 const load=f=>{
    const real=fs.realpathSync(f)
    assert(real.startsWith(dir+path.sep)&&/\.(jpg|png)$/.test(real)&&fs.statSync(real).size<4800000)
    return {type:'image',mimeType:real.endsWith('.png')?'image/png':'image/jpeg',data:fs.readFileSync(real).toString('base64')}
 }
 const decision=await choose(input,load,async ctx=>{
   const r=stream(reg,m,ctx,{reasoning:pref.thinking,sessionId:read('job.json').session+'-choice-retry'},
     p=>fs.writeFileSync('selection-retry/request.json',JSON.stringify(p)))
   return r.result()
 })
 fs.writeFileSync('selection-retry/choice.json',JSON.stringify(decision),{flag:'wx'})
}
main().catch(e=>{console.error(redact(e.message));process.exitCode=1})
