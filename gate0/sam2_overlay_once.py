import numpy as np, torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from PIL import Image
model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                   "/mnt/d/guomingqi/models/sam2.1-hiera-large/sam2.1_hiera_large.pt", device="cuda")
img = np.array(Image.open("/home/twin/smoke_test/sample_2048.jpg").convert("RGB"))
pred = SAM2ImagePredictor(model); pred.set_image(img)
masks, scores, _ = pred.predict(box=np.array([1228, 0, 2048, 546]), multimask_output=True)
k = int(np.argmax(scores))
m = masks[k].astype(np.uint8)
over = img.copy()
over[m == 1] = (0.45 * np.array([255, 170, 0]) + 0.55 * over[m == 1]).astype(np.uint8)
Image.fromarray(over).save("/home/twin/smoke_test/sam2_mask_overlay.jpg", quality=88)
print("overlay saved, best score:", round(float(scores[k]), 3))
