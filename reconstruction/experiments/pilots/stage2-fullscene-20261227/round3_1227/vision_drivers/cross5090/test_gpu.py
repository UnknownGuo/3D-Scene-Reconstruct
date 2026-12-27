from pathlib import Path
import unittest,json,hashlib,sys
from PIL import Image
import numpy as np
R=Path(__file__).resolve().parent;load=lambda p:json.loads(p.read_text());H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Cross(unittest.TestCase):
 def test_pair(self):
  self.assertTrue((R/'verified.json').is_file(),'no GPU receipt');self.assertEqual(load(R/'verified.json')['exit'],0);a=load(R/'registry.json');t=load(R/'inputs.json');self.assertEqual(len(a),5)
  for side in ['old','trial']:
   self.assertEqual(len(list((R/side).glob('*.png'))),len(a));self.assertEqual(len(list((R/side).glob('*.json'))),len(a))
   for v in a:
    im=R/side/(v['key']+'.png');p=load(im.with_suffix('.json'));self.assertEqual(p['model_sha'],t[side+'_'+v['site']+'.blend']);self.assertEqual(p['script'],H(R/'hires.py'));self.assertEqual(p['registry_sha'],H(R/'registry.json'));self.assertEqual(p['sha256'],H(im));self.assertEqual(p['device'],['NVIDIA GeForce RTX 5090']);self.assertEqual(p['engine'],'CYCLES');self.assertEqual(p['samples'],96);self.assertEqual(p['pose_hash'],v['pose_hash']);self.assertLess(p['max_KRT_px'],.05)
    with Image.open(im)as img:self.assertEqual(list(img.size),v['size']);self.assertGreater(sum(y-x for x,y in img.getextrema()),0)
    if side=='trial':
     old=load(R/'old'/(v['key']+'.json'));self.assertEqual(old['matrix_world'],p['matrix_world']);self.assertEqual(old['K'],p['K']);self.assertNotEqual(old['model_sha'],p['model_sha']);self.assertNotEqual(old['sha256'],p['sha256'])
if __name__=='__main__':unittest.main()
