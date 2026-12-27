"""Local zero-shot detections on frozen primary frames. No reference labels are loaded."""
from pathlib import Path
import json
import os
import sys
import time

from PIL import Image
import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path.home()/".cache/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
LABELS = {
    "window": ["window", "building window"],
    "door": ["door", "garage door", "entrance door"],
    "hvac": ["outdoor air conditioning unit", "rooftop HVAC unit", "air conditioner"],
    "solar_thermal": ["solar water heater", "solar heater with tank"],
    "pv_array": ["solar panel"],
    "chimney": ["chimney"],
    "vent": ["roof vent", "ventilation pipe"],
    "duct": ["metal ventilation duct"],
    "tank": ["water tank"],
}
PROMPTS = ["window. building window. door. garage door. entrance door.",
           "outdoor air conditioning unit. rooftop hvac unit. air conditioner. solar water heater. solar heater with tank. solar panel. chimney. roof vent. ventilation pipe. metal ventilation duct. water tank."]

def kind(text):
    label = text.lower().strip().rstrip(".")
    for k, aliases in LABELS.items():
        if label in [a.lower() for a in aliases]:
            return k
    for k, aliases in LABELS.items():
        if any(a.lower() in label for a in aliases):
            return k
    return None

def tile_list(w,h):
    yield 0,0,w,h
    if max(w,h) <= 840:
        return
    tw,th=min(w,770),min(h,650)
    for y in sorted(set((0,h-th))):
        for x in sorted(set((0,w-tw))):
            yield x,y,x+tw,y+th

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(5)
    torch.set_grad_enabled(False)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, local_files_only=True).to(device).eval()
    frozen = json.loads((ROOT/"inputs/frozen.json").read_text())
    for key in frozen["cases"]:
        dest = ROOT/"inputs"/key/"detections.json"
        if dest.exists():
            continue
        src = dest.parent
        frames = json.loads((src/"frames.json").read_text())["frames"]
        rows = []
        start = time.monotonic()
        for f in frames:
            with np.load(src/f["file"], allow_pickle=False) as z:
                image = Image.fromarray(z["rgb"][:,:,::-1])
            w,h=image.size
            for x,y,u,v in tile_list(w,h):
                im = image.crop((x,y,u,v))
                for n,prompt in enumerate(PROMPTS):
                    inp = processor(images=im, text=prompt, return_tensors="pt").to(device)
                    out = model(**inp)
                    views = processor.post_process_grounded_object_detection(out,inp.input_ids,threshold=.20,text_threshold=.18,target_sizes=[(v-y,u-x)])[0]
                    for b,s,l in zip(views["boxes"].cpu().numpy(),views["scores"].cpu().numpy(),views["text_labels"]):
                        k=kind(l)
                        if k and b[2]-b[0]>4 and b[3]-b[1]>4:
                            b=np.clip(b,[0,0,0,0],[u-x,v-y,u-x,v-y])+[x,y,x,y]
                            rows.append(dict(kind=k,label=l,frame=f["i"],box=b.tolist(),score=float(s),tile=[x,y,u,v]))
            print(key,f["i"],len(rows),flush=True)
        target = dest.with_suffix(".tmp")
        target.write_text(json.dumps(dict(key=key,model=str(MODEL),device=device,seconds=time.monotonic()-start,rows=rows),indent=1))
        target.replace(dest)

if __name__ == "__main__":
    main()
