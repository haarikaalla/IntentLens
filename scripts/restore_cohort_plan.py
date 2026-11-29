"""Reconstruct exact local manifests from authorised GUIDE files and pseudonymous public plan."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import load_manifest,app_name,TASK_FILES,BEHAVIOURS,HELP
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();repo=Path(__file__).resolve().parents[1];plan=json.loads((repo/'configs/cohort60_plan.json').read_text());a.output.mkdir(parents=True,exist_ok=True)
for name,expected in plan['raw_input_sha256'].items():
 path=a.data/name;content=path.read_bytes()
 if name.endswith('.csv'):content=content.replace(b'\r\n',b'\n')
 if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Dataset revision/content mismatch: '+name)
assets=load_manifest(a.data);byid={r['asset_id']:r for r in assets};byhash={hashlib.sha256(r['video_id'].encode()).hexdigest():r['video_id']for r in assets};groups={byhash[r['sha256']]:r['split']for r in plan['recordings']};media=[]
for entry in plan['assets']:
 item=dict(byid[entry['asset_id']],bytes=entry['bytes']);item['end']=None if item['kind']=='full'else item['end'];item['split']=groups[item['video_id']];media.append(item)
raw={t:json.loads((a.data/f).read_text())for t,f in TASK_FILES.items()};rows=[]
for entry in plan['rows']:
 task,index=entry['sample_id'].split(':');r=raw[task][int(index)];label=BEHAVIOURS.index(r['label'])if task=='behaviour'else HELP[r['type']]if task=='help'else 'ABCD'.index(r['answer'])
 row={'sample_id':entry['sample_id'],'task':task,'video_id':r['video_id'],'application':app_name(r['video_id']),'start':r['start_time'],'end':r['end_time'],'label':label,'asset_id':entry['asset_id'],'local_status':entry['local_status'],'split':groups[r['video_id']]}
 if task=='help':row['help_type']=r['type']
 rows.append(row)
outputs={'candidate_60_balanced_media.json':json.dumps(media,indent=2)+'\n','candidate_60_balanced_splits.json':json.dumps(groups,indent=2)+'\n','candidate_60_balanced_annotations.jsonl':''.join(json.dumps(r,sort_keys=True)+'\n'for r in rows)}
for name,content in outputs.items():
 if hashlib.sha256(content.encode()).hexdigest()!=plan['expected_artifact_sha256'][name]:raise ValueError('Reconstructed manifest differs: '+name)
 (a.output/name).write_text(content)
manifest={'dataset_revision':plan['dataset_revision'],'raw_input_sha256':plan['raw_input_sha256'],'artifact_sha256':{'results/cohort_design/'+n:h for n,h in plan['expected_artifact_sha256'].items()},'status':'Restored approved acquisition manifest; final experimental support still requires validation'}
(a.output/'proposal_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Restored three exact manifests. No videos downloaded.')
