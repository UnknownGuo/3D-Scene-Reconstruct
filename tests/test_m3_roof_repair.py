import importlib.util
from pathlib import Path
import numpy as np
P=Path('/home/guo/data2/colmap_dense/m3_20261215/src/scratch/m3/roof/roof_repair.py')
s=importlib.util.spec_from_file_location('roof_repair',P); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
def test_only_direct_building_can_change():
 v=np.array([[0.,0.,10.],[1.,0.,10.],[1.,1.,10.],[0.,1.,10.],[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
 f=np.array([[0,1,2],[0,2,3],[4,5,6]])
 a={'label_id':np.array([2,3,2],np.uint8),'direct_label_id':np.array([1,3,1],np.uint8),'direct_class_view_count':np.array([2,9,2],np.uint16)}
 *_,old,new,why=m.audit(v,f,a,[(.5,.5,10.)],0,2,5)
 assert old.tolist()==[2,3,2] and new.tolist()==[1,3,2] and why.tolist()==[1,0,0]
def test_voted_tree_never_promoted():
 v=np.array([[0.,0.,10.],[1.,0.,10.],[1.,1.,10.]])
 f=np.array([[0,1,2]])
 a={'label_id':np.array([4],np.uint8),'direct_label_id':np.array([7],np.uint8),'direct_class_view_count':np.array([20],np.uint16)}
 *_,new,why=m.audit(v,f,a,[(.5,.5,10.)],0,2,5)
 assert new.tolist()==[4] and why.tolist()==[0]
