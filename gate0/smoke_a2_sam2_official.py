import time, json, torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import numpy as np
from PIL import Image

ckpt = "/mnt/d/guomingqi/models/sam2.1-hiera-large/sam2.1_hiera_large.pt"
cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
t0 = time.time()
model = build_sam2(cfg, ckpt, device="cuda")
t_load = time.time() - t0
img = np.array(Image.open("/home/twin/smoke_test/sample_2048.jpg").convert("RGB"))
pred = SAM2ImagePredictor(model)
t0 = time.time()
pred.set_image(img)
t_set = time.time() - t0
t0 = time.time()
masks, scores, logits = pred.predict(box=np.array([1228, 0, 2048, 546]), multimask_output=False)
t_pred = time.time() - t0
res = {"load_s": round(t_load,2), "set_image_s": round(t_set,2), "predict_s": round(t_pred,3),
       "masks_shape": list(masks.shape), "score": round(float(scores[0]),3),
       "mask_area_px": int(masks[0].sum()), "peak_vram_mib": int(torch.cuda.max_memory_allocated()/2**20)}
print(json.dumps(res, ensure_ascii=False))
json.dump({"status":"OK", **res}, open("/home/twin/smoke_test/smoke_a2_sam2_official.json","w"), indent=2)
