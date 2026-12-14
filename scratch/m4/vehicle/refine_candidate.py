"""Re-segment candidate train crops at native scale with frozen SAM2; save masks and provenance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from common import load_config, _sha256_file


def refine(predictor, photo, initial):
    yy, xx = np.nonzero(initial)
    if not len(xx) or photo.shape[:2] != initial.shape:
        raise ValueError('invalid coarse mask')
    box = np.array([xx.min(), yy.min(), xx.max(), yy.max()])
    predictor.set_image(photo)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    masks = masks > 0
    iou = np.sum(masks & initial, axis=(1,2))/np.maximum(1,np.sum(masks | initial, axis=(1,2)))
    # Select the same vehicle, not a higher-scoring fragment or surrounding pavement.
    j = int(np.argmax(scores*iou))
    return masks[j].astype(bool), float(scores[j]), float(iou[j]), box.tolist()


def run(views, dest, names):
    cfg = load_config()['project']
    records = {}
    with (views/'view_quality.csv').open() as file:
        for row in csv.DictReader(file):
            if row['decision'] == 'accept':
                records[row['rgba_file']] = row
    dest.mkdir(exist_ok=False, parents=True)
    model = build_sam2(cfg['sam2_cfg'], cfg['sam2_ckpt'], device='cpu')
    predictor = SAM2ImagePredictor(model)
    result = []
    with torch.inference_mode():
        for filename in names:
            row = records[filename]
            if (row['split'] != 'train' or int(row['global_index']) % 5 == 0
                    or Path(filename).name != filename):
                raise ValueError('invalid source')
            with Image.open(views/filename) as file:
                image = np.array(file.convert('RGBA'))
            box = json.loads(row['crop_xyxy_source'])
            with Image.open(Path(cfg['photo_root'])/row['filename']) as src:
                rgb = np.array(src.crop(box).convert('RGB'))
            if not np.array_equal(image[:,:,:3],rgb):
                raise ValueError('crop pixels do not match original')
            mask, score, iou, prompt = refine(predictor, rgb, image[:,:,3]>0)
            out = np.dstack([rgb,mask.astype(np.uint8)*255])
            Image.fromarray(out).save(dest/filename)
            preview = np.where(mask[:,:,None], rgb, 180).astype(np.uint8)
            Image.fromarray(preview).save(dest/('check_'+filename))
            record = dict(filename=filename, gi=int(row['global_index']), crop_xyxy_source=box,
                          prompt_xyxy=prompt, sam_score=score, initial_iou=iou,
                          touches_border=bool(mask[0].any() or mask[-1].any() or
                                              mask[:,0].any() or mask[:,-1].any()),
                          pixels=int(mask.sum()), source_hash=hashlib.sha256(rgb.tobytes()).hexdigest(),
                          rgba_sha256=_sha256_file(dest/filename))
            result.append(record)
            print(filename,score,iou,record['touches_border'])
    report = dict(checkpoint=_sha256_file(cfg['sam2_ckpt']), config=cfg['sam2_cfg'],
                  source_table=_sha256_file(views/'view_quality.csv'), candidates=result)
    (dest/'native_sam.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('views', type=Path)
    ap.add_argument('dest', type=Path)
    ap.add_argument('names', nargs='+')
    args = ap.parse_args()
    run(args.views,args.dest,args.names)
