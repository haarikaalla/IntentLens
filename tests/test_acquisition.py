import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from acquire_cohort import check_row,check_mp4,asset_id,HOST
class AcquisitionTests(unittest.TestCase):
 def test_only_published_https_media_paths(self):
  for url in ['http://'+HOST+'/screens/a.mp4','https://example.com/screens/a.mp4','https://'+HOST+'/screens/a.exe','https://'+HOST+'/other/a.mp4','https://'+HOST+'/screens/a.mp4?redirect=bad']:
   with self.assertRaises(ValueError):check_row({'url':url,'asset_id':asset_id(url),'bytes':20})
  url='https://'+HOST+'/screens/a.mp4';check_row({'url':url,'asset_id':asset_id(url),'bytes':20})
 def test_reject_disguised_non_media(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'fake.mp4';p.write_bytes(b'<html>not video</html>')
   with self.assertRaises(ValueError):check_mp4(p)
if __name__=='__main__':unittest.main()
