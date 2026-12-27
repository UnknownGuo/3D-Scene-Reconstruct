from pathlib import Path
import unittest,subprocess
class Topology(unittest.TestCase):
 def test_self_crossing_closed(self):
  tool=Path('checks/cgal');self.assertTrue(tool.is_file(),'no exact intersection checker')
  v=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]];f=[[0,2,1],[0,1,3],[1,2,3],[0,3,2]]
  for n in (1,2):
   pts=v+[[x+.1 for x in p] for p in v]*(n-1);faces=f+[[x+4 for x in p]for p in f]*(n-1);text='OFF\n%d %d 0\n'%(len(pts),len(faces))+''.join('%g %g %g\n'%tuple(p)for p in pts)+''.join('3 %d %d %d\n'%tuple(t)for t in faces);out=subprocess.run([str(tool)],input=text,capture_output=True,text=True,check=True);self.assertEqual(list(map(int,out.stdout.split())),[1,n-1])
if __name__=='__main__':unittest.main()
