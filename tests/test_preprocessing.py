"""Synthetic fixture tests only; generated frames are never research data."""
import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import av
from PIL import Image
from intentlens.preprocessing import extract
class ExtractionTests(unittest.TestCase):
 def test_preserves_order_and_rgb_cache(self):
  with tempfile.TemporaryDirectory()as folder:
   root=Path(folder);media=root/'media';media.mkdir()
   with av.open(str(media/'fixture.mp4'),'w')as output:
    stream=output.add_stream('libx264',rate=10);stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
    for i in range(10):
     image=Image.new('RGB',(64,48),(i*20,0,0));frame=av.VideoFrame.from_image(image)
     for packet in stream.encode(frame):output.mux(packet)
    for packet in stream.encode():output.mux(packet)
   with av.open(str(media/'fixture.mp4'))as video:times=[f.time for f in video.decode(video.streams.video[0])]
   samples=root/'samples.jsonl';samples.write_text(json.dumps({'sample_id':'fixture','asset_id':'fixture','frame_times':times[:8],'split':'train'})+'\n')
   result=extract(samples,media,root/'frames')
   self.assertEqual(result['unique_cached_frames'],8)
   row=json.loads((root/'frames/frames.jsonl').read_text());self.assertEqual(row['frame_times'],times[:8])
   reds=[]
   for filename in row['frames']:
    with Image.open(root/'frames'/filename)as image:
     self.assertEqual(image.mode,'RGB');self.assertEqual(image.size,(384,384));reds.append(image.getpixel((192,192))[0])
   self.assertEqual(reds,sorted(reds))
   self.assertEqual(extract(samples,media,root/'frames')['unique_cached_frames'],8)
 def test_missing_media_fails(self):
  with tempfile.TemporaryDirectory()as folder:
   root=Path(folder);(root/'samples.jsonl').write_text(json.dumps({'sample_id':'fixture','asset_id':'missing','frame_times':[0.0],'split':'train'})+'\n')
   with self.assertRaises(Exception):extract(root/'samples.jsonl',root,root/'frames')
if __name__=='__main__':unittest.main()
