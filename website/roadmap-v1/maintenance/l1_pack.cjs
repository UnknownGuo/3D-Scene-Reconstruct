const fs=require('fs'),z=require('zlib'),crypto=require('crypto'),p=fs.readFileSync(process.argv[2]),i=p.indexOf('end_header\n')+11,n=138499,f=273336;
const raw=Buffer.alloc(6*n+10*f),pal=['000000','dc3c3c','78787d','288c3c','6ec86e','967850','3c6ec8','fad23c'],counts=pal.map(()=>0);
for(let j=0;j<n*3;j++)raw.writeInt16LE(Math.round((p.readFloatLE(i+4*j)-[277,-55,-72][j%3])*80),j*2)
const ids=Buffer.alloc(12*f)
for(let j=0;j<f;j++){
 const k=i+12*n+16*j,off=6*n+10*j;
 if(p[k]!==3)throw Error();p.copy(ids,j*12,k+1,k+13);
 for(let a=0;a<3;a++)raw.writeUIntLE(p.readUInt32LE(k+1+4*a),off+3*a,3)
 const id=pal.indexOf(p.toString('hex',k+13,k+16));if(id<0)throw Error();raw[off+9]=id;counts[id]++
}
if(crypto.createHash('sha1').update(ids).digest('hex')!=='b241ce0bd90700dea6593e1230f80c949e960acf'||counts.join()!= '46496,55590,49813,22122,57623,39235,312,2145')throw Error()
let patch=[]
for(let j=0;j<f;j++){
 let xyz=[0,0,0]
 for(let a=0;a<3;a++)for(let c=0;c<3;c++)xyz[c]+=p.readFloatLE(i+12*ids.readUInt32LE(j*12+4*a)+c*4)/3;
 if(Math.abs(xyz[0]-240)<75&&Math.abs(xyz[1]+58)<75)patch.push(j)
}
const result=Buffer.alloc(19*patch.length)
patch.forEach((j,t)=>{
 for(let a=0;a<3;a++)for(let c=0;c<3;c++){
 const val=Math.round((p.readFloatLE(i+12*ids.readUInt32LE(j*12+4*a)+c*4)-[240,-58,-98][c])*100)
 result.writeInt16LE(val,t*19+a*6+c*2)
 }
 result[t*19+18]=raw[n*6+j*10+9]
})
if(patch.length!==40286)throw Error()
fs.writeFileSync(process.argv[3],z.gzipSync(result,{level:9}).toString('base64'))
