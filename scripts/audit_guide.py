"""Audit locally authorised GUIDE files; optionally check media URLs with HEAD."""
import io,argparse,collections,csv,hashlib,json,math,re,urllib.request,urllib.error,concurrent.futures,datetime
from pathlib import Path

def audit(data):
 datasets={n:json.loads((data/n).read_text()) for n in ['1_taxonomy_annotations.json','2_intent_annotations.json','3_help_annotations.json']}
 full=list(csv.DictReader(io.StringIO((data/'video_urls.csv').read_text())));clips=list(csv.DictReader(io.StringIO((data/'segment_urls.csv').read_text())))
 fullids={r['video_id'] for r in full}; segments=collections.defaultdict(list)
 for r in clips:
  m=re.search(r'_segment_([\d.]+)_([\d.]+)\.mp4$',r['file_name'])
  if not m:raise ValueError('Unrecognised segment filename')
  segments[r['video_id']].append((*map(float,m.groups()),r['file_name']))
 report={'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'datasets':{},'files':{},'participants':'Unknown: no verified participant mapping','coverage_tolerance_seconds':0.002}
 for p in data.iterdir():
  if p.is_file():report['files'][p.name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 for name,rows in datasets.items():
  keys=collections.defaultdict(list);invalid=[];unmatched=[];matched=[];schemas=collections.Counter(); apps=collections.Counter()
  for i,r in enumerate(rows):
   schemas[','.join(sorted(r))]+=1;apps[re.split(r'_[AB]_Task_',r['video_id'])[0]]+=1
   k=(r['video_id'],r['start_time'],r['end_time']);keys[k].append(i)
   if not all(isinstance(r[t],(int,float)) and math.isfinite(r[t]) for t in ['start_time','end_time']) or not 0<=r['start_time']<r['end_time']:invalid.append(i)
   if 'options'in r and (set(r['options'])!={'A','B','C','D'} or r['answer']not in r['options'] or not all(isinstance(v,str) and v.strip() for v in r['options'].values())):invalid.append(i)
   urls=[u for a,b,u in segments[r['video_id']] if a<=r['start_time']+.002 and b>=r['end_time']-.002]
   if r['video_id']in fullids or urls:matched.append(i)
   else:unmatched.append({'row':i,'video_id':r['video_id'],'start':r['start_time'],'end':r['end_time'],'possible_trailing_underscore_alias':r['video_id'].endswith('_') and r['video_id'].rstrip('_')in(fullids|set(segments))})
  duplicates=[]
  for k,indices in keys.items():
   if len(indices)>1:duplicates.append({'interval':k,'rows':indices,'exact_rows_identical':len({json.dumps(rows[i],sort_keys=True) for i in indices})==1,'help_types':[rows[i].get('type')for i in indices]})
  report['datasets'][name]={'rows':len(rows),'recordings':len({r['video_id']for r in rows}),'applications':dict(apps),'schemas':dict(schemas),'labels':dict(collections.Counter(r.get('label',r.get('type','intent_mcq'))for r in rows)),'answer_positions':dict(collections.Counter(r['answer']for r in rows if 'answer'in r)),'invalid_rows':sorted(set(invalid)),'duplicate_intervals':duplicates,'manifest_matched_rows':len(matched),'unmatched':unmatched,'null_fields':sum(v is None for r in rows for v in r.values())}
 report['media']={'full_recordings':len(fullids),'clip_recordings':len({r['video_id']for r in clips}),'clip_files':len(clips),'unique_recordings':len(fullids|{r['video_id']for r in clips}),'full_clip_recording_overlap':len(fullids&{r['video_id']for r in clips})}
 return report,full+clips

def probe(r):
 result={'video_id':r['video_id'],'url':r['file_name']}
 for attempt in range(2):
  try:
   with urllib.request.urlopen(urllib.request.Request(r['file_name'],method='HEAD'),timeout=20) as response:
    return dict(result,status=response.status,bytes=int(response.headers.get('Content-Length',0)),content_type=response.headers.get('Content-Type'))
  except urllib.error.HTTPError as e:
   result.update(status=e.code)
   if e.code<500:return result
  except Exception as e:result.update(error=type(e).__name__+': '+str(e))
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check-media',action='store_true');a=p.parse_args()
 report,media=audit(a.data)
 if a.check_media:
  checks=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=12)as pool:
   for i,r in enumerate(pool.map(probe,media),1):
    checks.append(r)
    if i%200==0:print(f'Checked {i}/{len(media)} media links',flush=True)
  report['media_checks']=checks;report['media_status_counts']=dict(collections.Counter(str(r.get('status','error'))for r in checks))
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k not in ['media_checks','datasets','files']},indent=2))
if __name__=='__main__':main()
