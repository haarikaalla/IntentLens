"""GUIDE annotation loading, explicit exclusions and recording-only partitions."""
import array,bisect,collections,csv,hashlib,io,json,math,random,re
from pathlib import Path
from .media import asset_id
TASK_FILES={'behaviour':'1_taxonomy_annotations.json','intent':'2_intent_annotations.json','help':'3_help_annotations.json'}
BEHAVIOURS=['Task Understanding and Preparation','Ideation and Planning','Exploration and Decision-Making','Performing Actions','Frustration','Debugging','Seeking External Help','Waiting and Monitoring','Assessment']
HELP={'1_explicit':1,'2_implicit':1,'3_no_help':0}

def app_name(video_id):
    m=re.match(r'(.+)_[AB]_Task_\d+_',video_id)
    if not m:raise ValueError('Unrecognised recording identifier: '+video_id)
    return m.group(1)

def make_group_splits(video_ids,ratios,seed):
    """Assign groups before model results or media exclusions; largest remainder."""
    if set(ratios)!={'train','validation','calibration','test'} or any(v<=0 for v in ratios.values()) or abs(sum(ratios.values())-1)>1e-8:
        raise ValueError('Four positive split ratios must sum to one')
    apps=collections.defaultdict(list)
    for vid in sorted(set(video_ids)):apps[app_name(vid)].append(vid)
    result={}
    for app,vids in sorted(apps.items()):
        appseed=int(hashlib.sha256((str(seed)+':'+app).encode()).hexdigest()[:16],16)
        random.Random(appseed).shuffle(vids)
        counts={k:math.floor(len(vids)*v)for k,v in ratios.items()}
        order=sorted(ratios,key=lambda k:-(len(vids)*ratios[k]-counts[k]))
        for k in order[:len(vids)-sum(counts.values())]:counts[k]+=1
        offset=0
        for split,n in counts.items():
            for vid in vids[offset:offset+n]:result[vid]=split
            offset+=n
    return result

def select_timestamps(times,start,end,count,gap):
    """Nearest actual frame within the labelled interval, with boundary checks."""
    if count<2 or gap<0 or not start<end:raise ValueError('Invalid frame sampling configuration')
    lo=bisect.bisect_left(times,start-1e-6);hi=bisect.bisect_right(times,end+1e-6)
    actual=times[lo:hi]
    if len(actual)<count:return None,'insufficient_frames'
    if actual[0]-start>gap or end-actual[-1]>gap:return None,'incomplete_interval_coverage'
    chosen=[]
    for i in range(count):
        target=start+(end-start)*i/(count-1)
        j=bisect.bisect_left(actual,target)
        candidates=[k for k in (j-1,j)if 0<=k<len(actual)]
        chosen.append(actual[min(candidates,key=lambda k:(abs(actual[k]-target),actual[k]))])
    if len(set(chosen))<count:return None,'insufficient_distinct_sample_times'
    return chosen,'ok'

def load_manifest(data):
    assets=[]
    for name,kind in [('video_urls.csv','full'),('segment_urls.csv','clip')]:
        for row in csv.DictReader(io.StringIO((Path(data)/name).read_text())):
            url=row['file_name'];r={'video_id':row['video_id'],'url':url,'asset_id':asset_id(url),'kind':kind,'offset':0.0,'end':float('inf')}
            if kind=='clip':
                m=re.search(r'_segment_([\d.]+)_([\d.]+)\.mp4$',url)
                if not m:raise ValueError('Invalid clip filename')
                r['offset'],r['end']=map(float,m.groups())
            assets.append(r)
    return assets

def prepare(data,cache,validation,config,output):
    data,cache,output=map(Path,(data,cache,output));output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(config).read_text());assets=load_manifest(data)
    receipts={r['asset_id']:r for r in json.loads(Path(validation).read_text())['assets']}
    known_assets={r['asset_id']for r in assets}
    if not set(receipts)<=known_assets:raise ValueError('Validation includes unknown assets')
    if cfg.get('scope')!='pilot' and set(receipts)!=known_assets:raise ValueError('Full-scope validation inventory does not match manifests')
    groups=make_group_splits([r['video_id']for r in assets],cfg['split_ratios'],cfg['seed'])
    by_video=collections.defaultdict(list)
    for a in assets:by_video[a['video_id']].append(a)
    times_cache={};accepted=[];excluded=[];corrections=[];seen_help={}
    for task,filename in TASK_FILES.items():
        for index,row in enumerate(json.loads((data/filename).read_text())):
            vid=row['video_id'];start=row['start_time'];end=row['end_time'];sid=f'{task}:{index:05d}'
            base={'sample_id':sid,'task':task,'source_file':filename,'source_row':index,'video_id':vid,'start_time':start,'end_time':end}
            if not isinstance(start,(int,float))or not isinstance(end,(int,float))or not math.isfinite(start)or not math.isfinite(end)or not 0<=start<end:raise ValueError('Invalid interval '+sid)
            label=BEHAVIOURS.index(row['label'])if task=='behaviour'else HELP[row['type']]if task=='help'else list('ABCD').index(row['answer'])
            base['label']=label
            if vid not in by_video:
                reason='unverified_recording_alias'if vid.endswith('_')and vid.rstrip('_')in by_video else'missing_recording_media'
                excluded.append(dict(base,reason=reason));continue
            key=(vid,round(start,6),round(end,6))
            if task=='help':
                if key in seen_help:
                    oldlabel,oldid=seen_help[key]
                    if oldlabel!=label:raise ValueError('Conflicting binary help labels: '+sid)
                    corrections.append({'action':'collapse_repeated_binary_help_interval','retained':oldid,'excluded':sid,'reason':'Same interval and binary label; different help-content options retained only in raw data'})
                    excluded.append(dict(base,reason='duplicate_binary_help_interval'));continue
                seen_help[key]=(label,sid)
            tol=cfg['containment_tolerance_seconds']
            candidates=[a for a in by_video[vid]if a['offset']<=start+tol and a['end']>=end-tol]
            if cfg.get('scope')=='pilot':
                candidates=[a for a in candidates if a['asset_id']in receipts]
                if not candidates:
                    excluded.append(dict(base,reason='outside_pilot'));continue
            reasons=[];selected=None
            for a in sorted(candidates,key=lambda x:(x['kind']!='full',x['asset_id'])):
                r=receipts[a['asset_id']]
                if not r.get('complete')or not r.get('eligible_stream'):
                    reasons.append(r.get('reason','unvalidated'));continue
                if a['asset_id']not in times_cache:
                    ar=array.array('d');raw=(cache/(a['asset_id']+'.times')).read_bytes();ar.frombytes(raw);times_cache[a['asset_id']]=ar
                local_start=max(0.,start-a['offset']);local_end=end-a['offset']
                chosen,reason=select_timestamps(times_cache[a['asset_id']],local_start,local_end,cfg['frames_per_sequence'],cfg['max_endpoint_gap_seconds'])
                if chosen is not None:selected=(a,chosen);break
                reasons.append(reason)
            if selected is None:
                excluded.append(dict(base,reason='no_containing_media'if not candidates else'no_eligible_visual_sequence',details=sorted(set(reasons))));continue
            a,chosen=selected
            record=dict(base,application=app_name(vid),split=groups[vid],asset_id=a['asset_id'],asset_offset=a['offset'],frame_times=chosen)
            if task=='intent':record['options']=row['options']
            if task=='help':record['help_type']=row['type']
            accepted.append(record)
    for name,rows in [('samples.jsonl',accepted),('exclusions.jsonl',excluded),('corrections.jsonl',corrections)]:
        (output/name).write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in rows))
    (output/'recording_splits.json').write_text(json.dumps(groups,sort_keys=True,indent=2)+'\n')
    (output/'label_vocab.json').write_text(json.dumps({'behaviour':BEHAVIOURS,'help':{'0':'no_help','1':'help_needed'},'intent':'A-D candidate positions; not semantic classes'},indent=2)+'\n')
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    summary={'scope':cfg.get('scope','full'),'validated_assets':len(receipts),'accepted':len(accepted),'excluded':len(excluded),'group_counts':dict(collections.Counter(groups.values())),
             'exclusion_reasons':dict(collections.Counter(r['reason']for r in excluded)),
             'tasks':{},'split_hash':hashlib.sha256((output/'recording_splits.json').read_bytes()).hexdigest(),
             'samples_hash':hashlib.sha256((output/'samples.jsonl').read_bytes()).hexdigest()}
    for task in TASK_FILES:
        summary['tasks'][task]={}
        for split in cfg['split_ratios']:
            rows=[r for r in accepted if r['task']==task and r['split']==split]
            summary['tasks'][task][split]={'samples':len(rows),'recordings':len({r['video_id']for r in rows}),'labels':dict(collections.Counter(r['label']for r in rows))}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
