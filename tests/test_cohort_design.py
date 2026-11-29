"""Cohort and timing checks use synthetic software fixtures, never benchmark examples."""
import io,struct,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from inspect_timing import atoms
from design_cohort import violations,FLOORS,BEHAVIOURS,SPLITS
class CohortTests(unittest.TestCase):
 def test_missing_negative_help_is_rejected(self):
  stats={s:{'behaviour':dict.fromkeys(BEHAVIOURS,100),'intent_rows':100,'help':{'0':0,'1':100},'help_recordings':{'0':0,'1':20},'applications':dict.fromkeys(range(10),1),'sources':{'full':1,'clip':1}}for s in SPLITS}
  bad=violations(stats)
  self.assertEqual(len(bad),8)
  self.assertTrue(all(r[1]in ['help_0','help_groups_0']for r in bad))
 def test_atom_bounds_reject_truncation(self):
  with self.assertRaises(ValueError):list(atoms(io.BytesIO(struct.pack('>I4s',100,b'moov')),0,8))
 def test_atom_parser_skips_payload(self):
  data=struct.pack('>I4s',12,b'free')+b'xxxx'+struct.pack('>I4s',8,b'moov')
  self.assertEqual(list(atoms(io.BytesIO(data),0,len(data))),[(b'free',8,12),(b'moov',20,20)])
if __name__=='__main__':unittest.main()
