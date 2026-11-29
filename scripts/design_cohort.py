"""Offline annotation census and constrained candidate cohort search; no downloads/training."""
import argparse,collections,csv,hashlib,json,math,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import TASK_FILES,BEHAVIOURS,HELP,app_name,load_manifest,select_timestamps

SPLITS=['train','validation','calibration','test']
# Minimum exploratory support gates, not a power calculation or a guarantee of eligibility.
FLOORS={'train':{'behaviour':30,'intent':80,'help':60,'help_groups':10},
 'validation':{'behaviour':8,'intent':40,'help':20,'help_groups':5},
 'calibration':{'behaviour':8,'intent':40,'help':30,'help_groups':5},
 'test':{'behaviour':15,'intent':80,'help':50,'help_groups':10}}

def build(data,evidence):
 assets=load_manifest(data);byvid=collections.defaultdict(list);checks={r['url']:r for r in json.loads(Path(evidence).read_text())['media_checks']}
 for a in assets:a['bytes']=checks[a['url']]['bytes'];byvid[a['video_id']].append(a)
 rows=[];excluded=[];seen={}
 for task,file in TASK_FILES.items():
  for i,r in enumerate(json.loads((Path(data)/file).read_text())):
   sid=f'{task}:{i:05d}';vid=r['video_id'];label=BEHAVIOURS.index(r['label'])if task=='behaviour'else HELP[r['type']]if task=='help'else 'ABCD'.index(r['answer'])
   x={'sample_id':sid,'task':task,'video_id':vid,'application':app_name(vid),'start':r['start_time'],'end':r['end_time'],'label':label}
   if vid not in byvid:excluded.append(dict(x,reason='unverified_alias'if vid.endswith('_')and vid.rstrip('_')in byvid else'missing_recording'));continue
   if task=='help':
    key=(vid,round(x['start'],6),round(x['end'],6))
    if key in seen:
     if seen[key]!=label:raise ValueError('Conflicting help labels')
     excluded.append(dict(x,reason='duplicate_binary_help'));continue
    seen[key]=label;x['help_type']=r['type']
   candidates=[a for a in byvid[vid]if a['offset']<=x['start']+.002 and a['end']>=x['end']-.002]
   if not candidates:excluded.append(dict(x,reason='no_containing_media'));continue
   # Prefer maximum context containment; ties by asset ID, never by observed decode outcome.
   a=min(candidates,key=lambda a:(a['kind']!='full',-(a['end']-a['offset'])if a['kind']=='clip'else 0,a['asset_id']))
   x['asset_id']=a['asset_id'];rows.append(x)
 records={}
 for vid,aa in sorted(byvid.items()):
  rr=[r for r in rows if r['video_id']==vid];needed={r['asset_id']for r in rr}
  records[vid]={'video_id':vid,'application':app_name(vid),'source_kind':aa[0]['kind'],'rows':rr,'assets':[a for a in aa if a['asset_id']in needed]}
  records[vid]['vector']=[sum(r['task']=='behaviour'and r['label']==i for r in rr)for i in range(9)]+[sum(r['task']=='intent'for r in rr)]+[sum(r['task']=='help'and r['label']==i for r in rr)for i in range(2)]
  records[vid]['bytes']=sum(a['bytes']for a in records[vid]['assets'])
 return records,rows,excluded,assets

def stats(assign,records):
 out={}
 for split in SPLITS:
  ids=[v for v,s in assign.items()if s==split];rr=[r for v in ids for r in records[v]['rows']]
  out[split]={'recordings':len(ids),'applications':dict(collections.Counter(records[v]['application']for v in ids)),
   'sources':dict(collections.Counter(records[v]['source_kind']for v in ids)),
   'behaviour':{BEHAVIOURS[i]:sum(r['task']=='behaviour'and r['label']==i for r in rr)for i in range(9)},
   'intent_rows':sum(r['task']=='intent'for r in rr),'intent_answer_positions':dict(collections.Counter('ABCD'[r['label']]for r in rr if r['task']=='intent')),
   'help':{str(i):sum(r['task']=='help'and r['label']==i for r in rr)for i in range(2)},
   'help_recordings':{str(i):len({r['video_id']for r in rr if r['task']=='help'and r['label']==i})for i in range(2)},
   'behaviour_recordings':{BEHAVIOURS[i]:len({r['video_id']for r in rr if r['task']=='behaviour'and r['label']==i})for i in range(9)},
   'help_types':dict(collections.Counter(r['help_type']for r in rr if r['task']=='help'))}
 return out

def violations(st):
 bad=[]
 for s,d in st.items():
  f=FLOORS[s]
  for label,n in d['behaviour'].items():
   if n<f['behaviour']:bad.append([s,label,n,f['behaviour']])
  if d['intent_rows']<f['intent']:bad.append([s,'intent',d['intent_rows'],f['intent']])
  for label,n in d['help'].items():
   if n<f['help']:bad.append([s,'help_'+label,n,f['help']])
  for label,n in d['help_recordings'].items():
   if n<f['help_groups']:bad.append([s,'help_groups_'+label,n,f['help_groups']])
  if len(d['applications'])!=10:bad.append([s,'applications',len(d['applications']),10])
  if set(d['sources'])!={'full','clip'}:bad.append([s,'both_sources',len(d['sources']),2])
 return bad

def search(records,per_app,seed=2026,steps=16000,allocation=None):
 rng=random.Random(seed+per_app);apps=collections.defaultdict(list)
 for v,r in sorted(records.items()):apps[r['application']].append(v)
 # 6/app: 3/1/1/1. 8/app: 4/1/1/2. 10/app: 5/1/2/2.
 counts=allocation or {6:[3,1,1,1],8:[4,1,1,2],10:[5,1,2,2]}[per_app]
 assign={}
 for app,ids in sorted(apps.items()):
  rng.shuffle(ids);labels=[s for s,n in zip(SPLITS,counts)for _ in range(n)]+['excluded']*(len(ids)-per_app)
  assign.update(zip(ids,labels))
 def objective(a):
  vectors={s:[0]*14 for s in SPLITS};source={s:set()for s in SPLITS};b=0
  for v,s in a.items():
   if s=='excluded':continue
   r=records[v];vv=r['vector'];source[s].add(r['source_kind']);b+=r['bytes']
   for i,n in enumerate(vv):vectors[s][i]+=n
   for i in range(2):vectors[s][12+i]+=vv[10+i]>0
  loss=0.
  for s,x in vectors.items():
   f=FLOORS[s];limits=[f['behaviour']]*9+[f['intent']]+[f['help']]*2+[f['help_groups']]*2
   loss+=sum((max(0,m-n)/m)**2 for n,m in zip(x,limits))*1000
   loss+=(2-len(source[s]))*1000
  # Ensure both source strata per application when available; Canva has clips only.
  for app,ids in apps.items():
   available={records[v]['source_kind']for v in ids};chosen={records[v]['source_kind']for v in ids if a[v]!='excluded'}
   loss+=1000*len(available-chosen)
  return loss+b/1e10
 current=objective(assign);best=current;best_a=assign.copy();applist=sorted(apps)
 for i in range(steps):
  app=rng.choice(applist);a,b=rng.sample(apps[app],2)
  if assign[a]==assign[b]:continue
  assign[a],assign[b]=assign[b],assign[a];new=objective(assign)
  temp=max(.0002,2*(1-i/steps)**3)
  if new<=current or rng.random()<math.exp(min(0,(current-new)/temp)):current=new
  else:assign[a],assign[b]=assign[b],assign[a]
  if current<best:best=current;best_a=assign.copy()
 return {v:s for v,s in best_a.items()if s!='excluded'},best

def describe(assign,records):
 rr=[r for v in assign for r in records[v]['rows']];aa={a['asset_id']:a for v in assign for a in records[v]['assets']};st=stats(assign,records)
 return {'recordings':len(assign),'task_rows':len(rr),'unique_intervals':len({(r['video_id'],round(r['start'],6),round(r['end'],6))for r in rr}),
  'tasks':dict(collections.Counter(r['task']for r in rr)),'downloads':len(aa),'bytes':sum(a['bytes']for a in aa.values()),'source_recordings':dict(collections.Counter(records[v]['source_kind']for v in assign)),
  'source_assets':dict(collections.Counter(a['kind']for a in aa.values())), 'splits':st,'support_violations':violations(st),'media_eligibility':'UNVERIFIED except separately logged local checks'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='work/guide');p.add_argument('--evidence',default='outputs/guide_audit_verified.json');p.add_argument('--output',default='outputs/intentlens/results/cohort_design');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 records,rows,excluded,assets=build(a.data,a.evidence)
 def save(name,x):(out/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
 save('support_gates.json',FLOORS)
 (out/'annotation_inventory.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in rows));save('annotation_exclusions.json',excluded)
 local_path=out/'local_interval_validation.jsonl'
 if not local_path.exists():raise ValueError('Run audit_local_cohort.py before final candidate design')
 status={r['sample_id']:r for r in map(json.loads,local_path.read_text().splitlines())}
 known_bad={sid for sid,r in status.items()if r['status']=='ineligible'}
 planning_rows=[dict(r,local_status=status[r['sample_id']]['status'])for r in rows if r['sample_id']not in known_bad]
 for v,r in records.items():
  r['rows']=[x for x in planning_rows if x['video_id']==v];needed={x['asset_id']for x in r['rows']};r['assets']=[x for x in r['assets']if x['asset_id']in needed];r['bytes']=sum(x['bytes']for x in r['assets'])
  rr=r['rows'];r['vector']=[sum(x['task']=='behaviour'and x['label']==i for x in rr)for i in range(9)]+[sum(x['task']=='intent'for x in rr)]+[sum(x['task']=='help'and x['label']==i for x in rr)for i in range(2)]
 save('known_media_exclusions.json',[status[x]for x in sorted(known_bad)])
 with (out/'recording_inventory.csv').open('w',newline='')as f:
  fields=['video_id','application','source_kind','downloads','bytes']+['behaviour_'+str(i)for i in range(9)]+['intent','no_help','help'];w=csv.DictWriter(f,fields);w.writeheader()
  for v,r in records.items():w.writerow(dict(zip(fields,[v,r['application'],r['source_kind'],len(r['assets']),r['bytes']]+r['vector'])))
 proposals={}
 for key,n,allocation in [('60',6,None),('60_balanced',6,[2,1,1,2]),('70',7,[3,1,1,2]),('80',8,None),('100',10,None)]:
  assign,score=search(records,n,allocation=allocation);summary=describe(assign,records);summary['allocation_per_application']=allocation or {6:[3,1,1,1],8:[4,1,1,2],10:[5,1,2,2]}[n];proposals[key]=summary
  save('candidate_'+key+'_splits.json',assign)
  selected=[r for r in planning_rows if r['video_id']in assign];(out/f'candidate_{key}_annotations.jsonl').write_text(''.join(json.dumps(dict(r,split=assign[r['video_id']]),sort_keys=True)+'\n'for r in selected))
  media=[]
  for vid in assign:
   for item in records[vid]['assets']:
    x=dict(item,split=assign[vid]);x['end']=None if math.isinf(x['end'])else x['end'];media.append(x)
  save(f'candidate_{key}_media.json',media);print(key,summary['task_rows'],summary['bytes'],summary['support_violations'],flush=True)
 allsum={'recordings':len(records),'task_rows':len(rows),'tasks':dict(collections.Counter(r['task']for r in rows)),'unique_intervals':len({(r['video_id'],round(r['start'],6),round(r['end'],6))for r in rows}),'downloads_all_release':len(assets),'bytes_all_release':sum(a['bytes']for a in assets),'downloads_annotation_cover':sum(len(r['assets'])for r in records.values()),'bytes_annotation_cover':sum(r['bytes']for r in records.values()),'planning_rows_after_known_media_exclusions':len(planning_rows),'known_media_ineligible_rows':len(known_bad),'excluded':dict(collections.Counter(r['reason']for r in excluded))}
 save('cohort_comparison.json',{'inventory':allsum,'candidates':proposals,'seed':2026,'search_steps_per_candidate':16000,'status':'PROPOSED; no approval, expanded download, final split or training'})
 print(allsum)
if __name__=='__main__':main()
