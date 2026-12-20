"""Associate close-view boxes with their silhouettes and original camera measurements."""
import t07_semantics as t
from common import *
import torch
from PIL import Image
def run(s,model):
    root=base(s)/'v5-01p';meta=load(root/'views.json')
    h={r['file']:r['size'] for r in meta}
    rows=load(root/'triage.json');out=[]
    with torch.inference_mode():
        for key,f in rows.items():
            for r in f['all']:
                b=r['car']
                if not b:continue
                im=np.asarray(Image.open(root/'cars'/r['file']).convert('RGB'))
                model.set_image(im)
                box=np.asarray(b['b'],dtype='f')
                m,res,_=model.predict(box=box,multimask_output=False)
                mask=m[0].astype('u1')
                cont=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                if not cont:continue
                l=max(cont,key=cv2.contourArea)
                if cv2.contourArea(l)<850:continue
                out.append(dict(key=key,name=r['name'],mask_file=r['file'],outline=l[:,0],size=h[r['file']],box=b['b'],quality=float(res[0]),score=b['score']))
    save(root/'car_masks.json',out);print(s,len(out),flush=True)
if __name__=='__main__':
    import cv2
    torch.set_num_threads(2)
    model=t.SAM2ImagePredictor(t.build_sam2(t.SAM_CFG,t.SAM_CKPT,device='cuda'))
    for s in SITES:run(s,model)
