from pathlib import Path
import numpy as np,json
p=Path(__file__).resolve().parent/'ready/pine_sapling_small.crown.npz';z=np.load(p);m=json.loads(str(z['meta']));frac=np.ptp(z['v'],axis=0)/m['original_leaf_extent_m'];print('retained dimensions',frac,'faces removed',m['removed_detached_faces'])
assert np.all((frac>.90)&(frac<1.18)), 'lost a substantial fraction of source silhouette'
assert m['removed_detached_faces']<.07*len(z['f'])
