import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import make_group_splits,select_timestamps,app_name
class DataTests(unittest.TestCase):
 def test_groups_deterministic_order_independent(self):
  ids=[f'App_A_Task_1_{i}'for i in range(20)];ratios={'train':.6,'validation':.15,'calibration':.1,'test':.15}
  a=make_group_splits(ids,ratios,2026);b=make_group_splits(list(reversed(ids))+ids,ratios,2026)
  self.assertEqual(a,b);self.assertEqual(len(a),20);self.assertEqual(set(a.values()),set(ratios))
 def test_invalid_ratios(self):
  with self.assertRaises(ValueError):make_group_splits([],{'train':1},1)
 def test_preserve_delayed_video_start(self):
  frames=[2+i*.1 for i in range(81)]
  self.assertEqual(select_timestamps(frames,0,10,8,.5)[1],'incomplete_interval_coverage')
 def test_selection_never_uses_future_or_before_interval(self):
  times=[i*.1 for i in range(201)];chosen,reason=select_timestamps(times,3,10,8,.5)
  self.assertEqual(reason,'ok');self.assertEqual(len(set(chosen)),8);self.assertTrue(all(3<=t<=10 for t in chosen))
 def test_single_frame_rejected(self):
  self.assertEqual(select_timestamps([.1],0,1,8,.5)[1],'insufficient_frames')
 def test_repeated_times_rejected(self):
  self.assertEqual(select_timestamps([0]*8+[1]*8,0,1,8,.5)[1],'insufficient_distinct_sample_times')
 def test_multitoken_application(self):
  self.assertEqual(app_name('Premiere_Pro_A_Task_1_7_1'),'Premiere_Pro')
if __name__=='__main__':unittest.main()
