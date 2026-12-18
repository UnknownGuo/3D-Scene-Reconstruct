// Produce smaller screen renditions of large public illustrations for the static site.
// The original is always used for zoom and for pixel-aligned map comparisons.
const {chromium}=require("playwright-core");
const path=require("node:path"), fs=require("node:fs"),crypto=require("node:crypto");
const digest=data=>crypto.createHash("sha256").update(data).digest("hex");
const images=[
  "fig_1a_sparse_cloud.png","fig_1c_l1_mesh.png","fig_1d_facade_overlay.jpg",
  "fig_2c_instances.png","fig_3a_l2_blocks.png","fig_3b_depth.png",
  "fig_3b_overlap.png","fig_3b_proximity.png","fig_4b_canopy_profile.png","fig_4c_facade_boundary.jpg"
];
async function main(){
 const root=path.join(__dirname,"../assets/figures");
 const browser=await chromium.launch({channel:"chrome",args:["--disable-gpu","--disable-background-networking"]});
 const index={};
 try{
   const page=await browser.newPage();
   for(const src of images){
     const img=fs.readFileSync(path.join(root,src));
     const [href,w,h]=await page.evaluate(async data=>{
       const im=new Image();
       im.src=data;
       await im.decode();
       const c=document.createElement("canvas");
       const scale=Math.min(1,1100/Math.max(im.naturalWidth,im.naturalHeight));
       c.width=Math.round(im.naturalWidth*scale);c.height=Math.round(im.naturalHeight*scale);
       const g=c.getContext("2d");
       g.imageSmoothingQuality="high";
       g.drawImage(im,0,0,c.width,c.height);
       return [c.toDataURL("image/webp",.92),c.width,c.height];
     },"data:image/"+(src.endsWith(".jpg")?"jpeg":"png")+";base64,"+img.toString("base64"));
     const data=Buffer.from(href.split(",")[1],"base64");
     if(!href.startsWith("data:image/webp;")||data.length<2500||data.length>=img.length)throw Error(src);
     const file=src.replace(/\.[^.]+$/,".webp");
     const name="web_"+file;
     fs.writeFileSync(path.join(root,name),data);
     index[src]={source:digest(img),file:name,sha256:digest(data),width:w,height:h};
     console.log(src,w,h,img.length,data.length);
   }
   fs.writeFileSync(path.join(__dirname,"web_figures.json"),JSON.stringify(index,null,2)+"\n");
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
