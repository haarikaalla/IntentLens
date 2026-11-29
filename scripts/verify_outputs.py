"""Verify saved Phase 2 outputs independently of model code."""
import argparse,collections,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--splits',type=Path,required=True);p.add_argument('--frames',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rows=[json.loads(s)for s in (a.splits/'samples.jsonl').read_text().splitlines()]
excluded=[json.loads(s)for s in (a.splits/'exclusions.jsonl').read_text().splitlines()]
groups=json.loads((a.splits/'recording_splits.json').read_text());cfg=json.loads((a.splits/'config.json').read_text())
checks={
 'unique_sample_ids':len({r['sample_id']for r in rows})==len(rows),
 'no_accepted_excluded_overlap':not({r['sample_id']for r in rows}&{r['sample_id']for r in excluded}),
 'one_split_per_recording':all(len({r['split']for r in rows if r['video_id']==v})==1 for v in {r['video_id']for r in rows}),
 'assignments_match_manifest':all(groups[r['video_id']]==r['split']for r in rows),
 'eight_distinct_times':all(len(r['frame_times'])==len(set(r['frame_times']))==cfg['frames_per_sequence']for r in rows),
 'no_frames_outside_annotation':all(all(r['start_time']-1e-6<=t+r['asset_offset']<=r['end_time']+1e-6 for t in r['frame_times'])for r in rows),
 'no_duplicate_binary_help_intervals':len([r for r in rows if r['task']=='help'])==len({(r['video_id'],r['start_time'],r['end_time'])for r in rows if r['task']=='help'}),
 'no_transcript_or_audio_fields':all(not any(k in r for k in ['transcript','audio','narration','reasoning'])for r in rows),
 'no_intent_options_in_help_inputs':all('options'not in r for r in rows if r['task']=='help'),
 'accepted_nonempty':bool(rows),
}
if a.frames:
 from PIL import Image
 frames=[json.loads(s)for s in (a.frames/'frames.jsonl').read_text().splitlines()]
 checks['frame_manifest_covers_samples']={r['sample_id']for r in rows}=={r['sample_id']for r in frames}
 by_id={r['sample_id']:r for r in rows}
 checks['frame_manifest_times_match_samples']=all(r['frame_times']==by_id[r['sample_id']]['frame_times']and len(r['frames'])==cfg['frames_per_sequence']for r in frames)
 paths={s for r in frames for s in r['frames']};checks['all_images_valid_rgb']=True
 for f in paths:
  with Image.open(a.frames/f)as im:
   im.load()
   checks['all_images_valid_rgb']&=im.mode=='RGB' and im.size==tuple(cfg['frame_cache_size'])
result={'checks':checks,'all_passed':all(checks.values()),'samples_checked':len(rows),'scope':cfg.get('scope','unspecified')+'; no participant-independence claim'}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if not all(checks.values()):raise SystemExit(1)
