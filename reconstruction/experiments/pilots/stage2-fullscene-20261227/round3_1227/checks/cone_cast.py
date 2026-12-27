from core import *
import os,sys,argparse
from pathlib import Path
X=Path(__file__).resolve().parents[1];os.environ['HOME']=str(X/'checks'/'rtcpu');Path(os.environ['HOME']).mkdir(exist_ok=True)
sys.path.append(str(Path(os.environ['RT']).parents[1]/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
import check_clearance as cc
cc.dr.set_thread_count(3);assert cc.mi.variant()=='llvm_ad_rgb' and Path(cc.__file__)==P/'src/check_clearance.py'
for s in sys.argv[1:]:
 d=X/'rays_motion';assert not (d/s).exists() and not os.environ['CUDA_VISIBLE_DEVICES'];cc.run(s,argparse.Namespace(mesh=X/'motion',rays=P/'work/lines',dest=d));print('done',s,flush=True)