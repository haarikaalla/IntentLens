"""Validate every approved interval, preserving approved source mapping and split proposal."""
import array,collections,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import BEHAVIOURS,TASK_FILES,select_timestamps,app_name,load_manifest
from design_cohort import stats,violations

def main():
 root=Path(__file__).resolve().parents[3];proposal=root/'outputs/intentlens/results/cohort_design';out=root/'outputs/intentlens/data/splits/cohort60_validated';out.mkdir(parents=True,exist_ok=True);result=root/'outputs/intentlens/results/cohort60_validation';cache=root/'work/phase2/cohort60_media'
 provenance=json.loads((proposal/'proposal_manifest.json').read_text())
 for name in ['candidate_60_balanced_annotations.jsonl','candidate_60_balanced_media.json','candidate_60_balanced_splits.json']:
  expected=provenance['artifact_sha256']['results/cohort_design/'+name]
  if hashlib.sha256((proposal/name).read_bytes()).hexdigest()!=expected:raise ValueError('Approved proposal changed: '+name)
 rows=list(map(json.loads,(proposal/'candidate_60_balanced_annotations.jsonl').read_text().splitlines()));assets={r['asset_id']:r for r in json.loads((proposal/'candidate_60_balanced_media.json').read_text())};groups=json.loads((proposal/'candidate_60_balanced_splits.json').read_text());cfg=json.loads((root/'outputs/intentlens/configs/data.json').read_text());cfg['scope']='approved_cohort60_validation';cfg['group_splits_status']='Proposed recording assignments preserved; final experimental freeze requires review'
 validation=json.loads((result/'media_validation.json').read_text());receipts={r['asset_id']:r for r in validation['assets']}
 if validation.get('download_errors')or set(receipts)!=set(assets):raise ValueError('Approved media inventory has not completed acquisition/validation')
 if any(not r.get('complete')for r in receipts.values()):raise ValueError('Incomplete media decoding; resolve before preparing cohort')
 raw={task:json.loads((root/'work/guide'/filename).read_text())for task,filename in TASK_FILES.items()};times={};accepted=[];excluded=[];intervals=[]
 for row in rows:
  asset=assets[row['asset_id']];receipt=receipts[row['asset_id']];task=row['task'];index=int(row['sample_id'].split(':')[1]);source=raw[task][index]
  if source['video_id']!=row['video_id']or source['start_time']!=row['start']or source['end_time']!=row['end']:raise ValueError('Raw annotation changed')
  if row['split']!=groups[row['video_id']]:raise ValueError('Recording assignment changed')
  base={'sample_id':row['sample_id'],'task':task,'source_file':TASK_FILES[task],'source_row':index,'video_id':row['video_id'],'application':row['application'],'start_time':row['start'],'end_time':row['end'],'label':row['label'],'asset_id':row['asset_id'],'asset_offset':asset['offset'],'split':row['split']}
  reason=receipt.get('reason');chosen=None
  if receipt.get('eligible_stream'):
   if row['asset_id']not in times:
    ar=array.array('d');ar.frombytes((cache/(row['asset_id']+'.times')).read_bytes())
    if 'byte order '+sys.byteorder not in receipt['timestamp_format']:ar.byteswap()
    if len(ar)!=receipt['video_frames']or any(b<a for a,b in zip(ar,ar[1:])):raise ValueError('Invalid timestamp cache')
    times[row['asset_id']]=ar
   chosen,reason=select_timestamps(times[row['asset_id']],max(0,row['start']-asset['offset']),row['end']-asset['offset'],cfg['frames_per_sequence'],cfg['max_endpoint_gap_seconds'])
  intervals.append(dict(base,eligible=chosen is not None,reason=reason))
  if chosen is None:excluded.append(dict(base,reason=reason));continue
  base['frame_times']=chosen
  if task=='intent':base['options']=source['options']
  if task=='help':base['help_type']=source['type']
  accepted.append(base)
 for name,rr in [('samples.jsonl',accepted),('exclusions.jsonl',excluded),('interval_validation.jsonl',intervals)]:
  (out/name).write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in rr))
 (out/'recording_splits.json').write_text(json.dumps(groups,sort_keys=True,indent=2)+'\n');(out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');(out/'label_vocab.json').write_text(json.dumps({'behaviour':BEHAVIOURS,'help':{'0':'no_help','1':'help_needed'},'intent':'sample-specific candidate positions, not global intent classes'},indent=2)+'\n')
 source_types={a['video_id']:a['kind']for a in load_manifest(root/'work/guide')}
 records={vid:{'video_id':vid,'application':app_name(vid),'source_kind':source_types[vid],'rows':[r for r in accepted if r['video_id']==vid]}for vid in groups}
 support=stats(groups,records);failures=violations(support)
 summary={'scope':'Approved 60-recording media and interval validation only; no training or final split freeze','candidate_rows':len(rows),'accepted_rows':len(accepted),'excluded_rows':len(excluded),'accepted_recordings':len({r['video_id']for r in accepted}),'accepted_assets':len({r['asset_id']for r in accepted}),'accepted_unique_intervals':len({(r['video_id'],round(r['start_time'],6),round(r['end_time'],6))for r in accepted}),'accepted_tasks':dict(collections.Counter(r['task']for r in accepted)),'exclusion_reasons':dict(collections.Counter(r['reason']for r in excluded)),'splits':support,'support_gate_failures':failures,'support_gates_passed':not failures,'applications':{},'source_types':{}}
 for app in sorted({r['application']for r in rows}):
  aa=[r for r in accepted if r['application']==app];ee=[r for r in excluded if r['application']==app];summary['applications'][app]={'accepted':len(aa),'excluded':len(ee),'tasks':dict(collections.Counter(r['task']for r in aa)),'help_labels':dict(collections.Counter(r['label']for r in aa if r['task']=='help'))}
 for kind in ['full','clip']:
  aa=[r for r in accepted if assets[r['asset_id']]['kind']==kind];ee=[r for r in excluded if assets[r['asset_id']]['kind']==kind];summary['source_types'][kind]={'accepted':len(aa),'excluded':len(ee)}
 summary['class_eligibility']={task:{str(label):{'accepted':sum(r['task']==task and r['label']==label for r in accepted),'excluded':sum(r['task']==task and r['label']==label for r in excluded)}for label in sorted({r['label']for r in rows if r['task']==task})}for task in TASK_FILES}
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(result/'cohort_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
