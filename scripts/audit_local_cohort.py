"""Validate local evidence only; never downloads media or changes eligibility."""
import array,collections,hashlib,json,sys,time
from pathlib import Path
import av
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import select_timestamps
from design_cohort import build

def main():
 records,rows,excluded,assets=build('work/guide','outputs/guide_audit_verified.json');amap={a['asset_id']:a for a in assets};local={};bench=[]
 for folder in ['work/phase2/pilot_media','work/phase2/media']:
  for p in sorted(Path(folder).glob('*.json')):
   r=json.loads(p.read_text());key=r['asset_id'];media=p.with_suffix('.mp4');tp=p.with_suffix('.times')
   if not r.get('complete')or not media.exists()or not tp.exists():continue
   h=hashlib.sha256()
   with media.open('rb')as f:
    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
   if h.hexdigest()!=r['sha256']:raise ValueError('Media checksum changed '+key)
   times=array.array('d');times.frombytes(tp.read_bytes())
   if 'byte order '+sys.byteorder not in r['timestamp_format']:times.byteswap()
   if len(times)!=r['video_frames']or any(a>b for a,b in zip(times,times[1:])):raise ValueError('Invalid timestamp cache')
   if amap[key]['kind']=='full':
    begin=time.perf_counter()
    with av.open(str(media))as c:
     s=c.streams.video[0];s.thread_count=1;fresh=array.array('d',(f.time for f in c.decode(s)if f.time is not None))
    elapsed=time.perf_counter()-begin
    if fresh!=times:raise ValueError('Re-decoded timestamps differ')
    bench.append({'asset_id':key,'frames':len(fresh),'media_seconds':fresh[-1]-fresh[0],'decode_seconds':elapsed,'frames_per_second':len(fresh)/elapsed})
    print('Verified local full recording',r['video_id'],round(elapsed,2),'seconds',flush=True)
   local[key]={'receipt':r,'times':times,'path':str(media)}
 result=[]
 for row in rows:
  a=amap[row['asset_id']];x={'sample_id':row['sample_id'],'asset_id':a['asset_id'],'video_id':row['video_id'],'task':row['task']}
  if a['asset_id']not in local:x.update(status='unverified',reason='not_available_locally')
  else:
   r=local[a['asset_id']]
   if not r['receipt']['eligible_stream']:x.update(status='ineligible',reason=r['receipt']['reason'])
   else:
    chosen,reason=select_timestamps(r['times'],max(0,row['start']-a['offset']),row['end']-a['offset'],8,.5)
    x.update(status='eligible'if chosen else'ineligible',reason=reason)
    if chosen:x['frame_times']=chosen
  result.append(x)
 out=Path('outputs/intentlens/results/cohort_design');(out/'local_interval_validation.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in result))
 report={'validated_local_assets':len(local),'asset_ids':sorted(local),'full_recording_decode_benchmarks':bench,'interval_status_counts':dict(collections.Counter(r['status']for r in result)),'eligible_by_task':dict(collections.Counter(r['task']for r in result if r['status']=='eligible')),'ineligibility_reasons':dict(collections.Counter(r['reason']for r in result if r['status']=='ineligible')),'scope':'Local files only, no population yield estimate; cached pilot timestamp arrays checked structurally; four full videos re-decoded'}
 (out/'local_validation_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
