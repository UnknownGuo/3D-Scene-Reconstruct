from common import *
s,batch,stage=sys.argv[1:];root=work(s,batch);d,mp=mapping(s,root)
check(batch.startswith('rc5-temp-') and stage in ('T07aux','T07seg'),'controlled input')
if stage=='T07aux':
 from aux import main
 main([s],batch)
else:
 import t07_semantics as det
 net='IDEA-Research/grounding-dino-base'
 proc=det.AutoProcessor.from_pretrained(net,local_files_only=True)
 gd=det.AutoModelForZeroShotObjectDetection.from_pretrained(net,local_files_only=True).cuda().eval()
 pred=det.SAM2ImagePredictor(det.build_sam2(det.SAM_CFG,det.SAM_CKPT,device='cuda'))
 det.run(s,d,mp,root/'seg',sorted(mp),proc,gd,pred,False)
