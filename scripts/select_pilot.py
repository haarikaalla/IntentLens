"""Freeze a 40-clip application/duration-stratified pilot before media outcomes."""
import sys,json,random,hashlib,collections,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import load_manifest,app_name
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assets=[r for r in load_manifest(a.data)if r['kind']=='clip']
checks={r['url']:r for r in json.loads(a.evidence.read_text())['media_checks']}
by_app=collections.defaultdict(list)
for asset in assets:by_app[app_name(asset['video_id'])].append(asset)
selected=[];strata=[]
for app,rows in sorted(by_app.items()):
 rows.sort(key=lambda r:(r['end']-r['offset'],r['url']));half=len(rows)//2;used=set()
 for name,pool in [('shorter_half',rows[:half]),('longer_half',rows[half:])]:
  seed=int(hashlib.sha256(('2026:'+app+':'+name).encode()).hexdigest()[:16],16)
  candidates=pool.copy();random.Random(seed).shuffle(candidates);chosen=[]
  for r in candidates:
   if r['video_id']not in used:chosen.append(r);used.add(r['video_id'])
   if len(chosen)==2:break
  if len(chosen)<2:
   for r in candidates:
    if r not in chosen:chosen.append(r)
    if len(chosen)==2:break
  if len(chosen)<2:raise ValueError('Insufficient clips for '+app)
  strata.append({'application':app,'stratum':name,'population_clips':len(pool),'duration_min':min(r['end']-r['offset']for r in pool),'duration_max':max(r['end']-r['offset']for r in pool)})
  for r in chosen:selected.append(dict(checks[r['url']],asset_id=r['asset_id'],application=app,stratum=name,source_start=r['offset'],source_end=r['end'],duration=r['end']-r['offset']))
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps({'seed':2026,'scope':'pilot only; no population failure-rate estimation','strategy':'Per application: duration-sorted halves; seeded random order; select two clips from each half preferring distinct recording IDs across all four clips; fill remaining slots from the same seeded order if fewer recordings are available. No outcome, byte-size, or previous failure-based filtering. Full recordings are outside the sampling frame.','strata':strata,'media_checks':selected},indent=2)+'\n')
print(json.dumps({'clips':len(selected),'recordings':len({r['video_id']for r in selected}),'bytes':sum(r['bytes']for r in selected),'duration_min':min(r['duration']for r in selected),'duration_max':max(r['duration']for r in selected)},indent=2))
