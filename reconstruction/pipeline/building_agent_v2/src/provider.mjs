import {EnvHttpProxyAgent,fetch as httpFetch} from 'undici'
const dispatcher=new EnvHttpProxyAgent({connect:{timeout:26000}})
import { ModelRuntime } from '@earendil-works/pi-coding-agent'

export const standard='opencode-go/deepseek-v4.1-flash'
function goKey(){return process.env.OPENCODE_API_KEY?.trim()}
export function redact(s){
 const key=goKey()
 return (key?String(s).replaceAll(key,'[hidden]'):String(s)).replace(/(?:bearer\s+|sk-)[^\s"']+/ig,'[hidden]').slice(0,700)
}
export async function runtime(){
 const r=await ModelRuntime.create({allowModelNetwork:false})
 const k=goKey()
 if(k)await r.setRuntimeApiKey('opencode-go',k)
 return r
}
export function resolve(r,spec){
 const id=spec.model,cut=id.indexOf('/')
 const m=r.getModel(id.slice(0,cut),id.slice(cut+1))
 if(!m)throw Error('unknown Pi model '+id)
 if(!m.input.includes('image'))throw Error('model needs image input')
 const level=spec.thinking
 if(level!=='off'&&(!m.reasoning||m.thinkingLevelMap?.[level]===null))throw Error('unsupported reasoning level '+level)
 return m
}
export function stream(r,m,ctx,opts,record){
 return r.streamSimple(m,ctx,{...opts,fetch:(url,init)=>httpFetch(url,{...init,dispatcher}),timeoutMs:780000,maxTokens:Math.min(m.maxTokens,49152),maxRetries:1,
    headers:m.provider==='opencode-go'?{'User-Agent':'BuildingAgent/0.1.0','x-opencode-session':opts.sessionId}:undefined,
    onPayload:(p)=>{
      const effort=p.reasoning_effort||p.reasoning?.effort||p.thinking?.type
      record({effort,model:p.model,images:JSON.stringify(p.messages??p.input??[]).match(/data:image\//g)?.length||0})
    }})
}
