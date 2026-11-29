"""Read-only local MP4 timing diagnosis. Diagnostic demux settings never feed samples."""
import argparse,collections,hashlib,json,struct,time
from pathlib import Path
import av

def atoms(f,start,end):
 pos=start
 while pos+8<=end:
  f.seek(pos);size,typ=struct.unpack('>I4s',f.read(8));header=8
  if size==1:size=struct.unpack('>Q',f.read(8))[0];header=16
  if size==0:size=end-pos
  if size<header or pos+size>end:raise ValueError('Invalid MP4 atom')
  yield typ,pos+header,pos+size
  pos+=size

def edit_lists(path):
 tracks=[];movie_scale=None
 with path.open('rb')as f:
  for typ,start,end in atoms(f,0,path.stat().st_size):
   if typ!=b'moov':continue
   for kind,a,b in atoms(f,start,end):
    if kind==b'mvhd':
     f.seek(a);v=f.read(1)[0];f.seek(a+(20 if v else 12));movie_scale=struct.unpack('>I',f.read(4))[0]
    if kind!=b'trak':continue
    track={'handler':None,'edits':[]}
    for t,c,d in atoms(f,a,b):
     if t==b'mdia':
      for tt,e,g in atoms(f,c,d):
       if tt==b'hdlr':f.seek(e+8);track['handler']=f.read(4).decode('ascii')
     if t==b'edts':
      for tt,e,g in atoms(f,c,d):
       if tt!=b'elst':continue
       f.seek(e);v=f.read(1)[0];f.read(3);n=struct.unpack('>I',f.read(4))[0]
       for _ in range(n):
        duration,media_time=struct.unpack('>Qq'if v else '>Ii',f.read(16 if v else 8));rate=struct.unpack('>hh',f.read(4));track['edits'].append({'duration_movie_units':duration,'media_time':media_time,'rate':rate})
    tracks.append(track)
 return {'movie_timescale':movie_scale,'tracks':tracks}

def inspect(path):
 result={'path':str(path),'bytes':path.stat().st_size};result.update(edit_lists(path))
 with av.open(str(path))as c:
  result['container_metadata']=dict(c.metadata);result['streams']=[{'type':s.type,'codec':s.codec_context.name,'start_seconds':float(s.start_time*s.time_base)if s.start_time is not None else None,'duration_seconds':float(s.duration*s.time_base)if s.duration is not None else None}for s in c.streams]
  if c.streams.video:
   s=c.streams.video[0];packets=[]
   for p in c.demux(s):
    if p.pts is not None:packets.append({'pts':float(p.pts*p.time_base),'dts':float(p.dts*p.time_base)if p.dts is not None else None,'keyframe':p.is_keyframe})
    if len(packets)>=3:break
   result['first_video_packets']=packets
 if any(s['type']=='video'for s in result['streams']):
  for label,opts in [('default',{}),('ignore_editlist_diagnostic_only',{'ignore_editlist':'1'})]:
   with av.open(str(path),options=opts)as c:
    s=c.streams.video[0];s.thread_count=1;frames=[]
    for frame in c.decode(s):
     frames.append({'time':frame.time,'keyframe':frame.key_frame})
     if len(frames)==3:break
    result[label]=frames
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/intentlens/results/cohort_design/timestamp_diagnostics.json');a=p.parse_args()
 sel=json.loads(Path('outputs/intentlens/results/pilot_selection.json').read_text())['media_checks'];out=[]
 for row in sel:
  path=Path('work/phase2/pilot_media')/(row['asset_id']+'.mp4');r=inspect(path);r.update(asset_id=row['asset_id'],video_id=row['video_id'],source_start=row['source_start'],source_end=row['source_end']);out.append(r)
 Path(a.output).write_text(json.dumps({'purpose':'read-only diagnosis; no timing/eligibility changes','files':out},indent=2)+'\n')
 # Controlled diagnostic on the first frozen pilot file, without modifying any sample cache.
 path=Path(out[0]['path']);control={}
 for label,opts in [('default',{}),('ignore_editlist_diagnostic_only',{'ignore_editlist':'1'})]:
  times=[];digest=hashlib.sha256()
  with av.open(str(path),options=opts)as container:
   stream=container.streams.video[0];stream.thread_count=1
   for frame in container.decode(stream):times.append(frame.time);digest.update(frame.to_image().tobytes())
  control[label]={'frames':len(times),'first_time':times[0],'last_time':times[-1],'ordered_rgb_sha256':digest.hexdigest()}
 control['same_decoded_pixels']=control['default']['ordered_rgb_sha256']==control['ignore_editlist_diagnostic_only']['ordered_rgb_sha256']
 (Path(a.output).parent/'editlist_control.json').write_text(json.dumps(control,indent=2)+'\n')
 print('Inspected',len(out),'clips')
 print('First video frame >0.5s:',sum(r['default'][0]['time']>.5 for r in out))
 print('Video empty edits:',sum(any(t['handler']=='vide'and any(e['media_time']==-1 for e in t['edits'])for t in r['tracks'])for r in out))
 print(json.dumps(out[0],indent=2))
if __name__=='__main__':main()
