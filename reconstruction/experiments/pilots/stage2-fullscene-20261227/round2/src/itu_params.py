import json,sys
from pathlib import Path
import mitsuba as mi
mi.set_variant('llvm_ad_mono_polarized')
from sionna.rt.radio_materials.itu import itu_material
from importlib.metadata import version
names=['metal','glass','concrete','brick','wood']
assert version('sionna-rt').startswith('2.2.')
freq=3500000000
values={k:list(map(float,itu_material(k,freq)))for k in names}
Path(sys.argv[1]).write_text(json.dumps(dict(sionna=version('sionna-rt'),hz=freq,itu=values),indent=1)+'\n')
print(values)
