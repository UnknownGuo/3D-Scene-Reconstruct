from core import *
import numpy as np,sys
from pathlib import Path
from rtmodel import digest
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sys.path.insert(0,str(B/'ground_d'))
from rays_gate import contact,compare
for site in sys.argv[2:]:
 d=X/sys.argv[1]/site; a,b=contact(B/'ground_d/out'/site/'rays');c,e=contact(d);z=np.load(X/'motion'/site/'interp.npz');assert b['observations']==e['observations'] and b['total']==e['total'] and e['script']==b['script'] and e['f_sha']==b['f_sha'] and digest(z['v'])==e['xyz_sha'];print(site,b['total'],compare(a,c),[(k,len(c[k]['early']),len(set(c[k]['early'])-set(a[k]['early'])))for k in a],[(k,b['candidates']['background'][k],e['candidates']['background'][k])for k in ['early','dual_view','repeat_gt2m_vertical']],flush=True);assert compare(a,c)