"""Extract eight validated RGB frames per sample without reading audio."""
import collections,hashlib,json
from pathlib import Path
import av
from PIL import Image,ImageOps

def extract(samples_path,media_cache,frame_cache,size=(384,384)):
    media_cache,frame_cache=Path(media_cache),Path(frame_cache)
    frame_cache.mkdir(parents=True,exist_ok=True)
    samples=[json.loads(line)for line in Path(samples_path).read_text().splitlines()]
    by_asset=collections.defaultdict(list)
    for row in samples:by_asset[row['asset_id']].append(row)
    manifest=[]
    for asset,rows in sorted(by_asset.items()):
        wanted=sorted({t for r in rows for t in r['frame_times']});saved={}
        # A shared chronological pass avoids repeated seeks, codec-keyframe offsets,
        # and storing the same frame twice for overlapping task annotations.
        with av.open(str(media_cache/(asset+'.mp4')))as container:
            stream=container.streams.video[0];stream.thread_count=1;i=0
            for frame in container.decode(stream):
                if frame.time is None:continue
                while i<len(wanted) and wanted[i]<frame.time-1e-6:
                    raise ValueError(f'Previously validated frame missing: {asset} at {wanted[i]}')
                if i<len(wanted)and abs(frame.time-wanted[i])<=1e-6:
                    key=hashlib.sha256(f'{asset}:{wanted[i]:.9f}:{size}'.encode()).hexdigest()[:24]
                    relative=key+'.png';path=frame_cache/relative
                    if not path.exists():
                        rgb=frame.to_image().convert('RGB')
                        image=ImageOps.pad(rgb,size,method=Image.Resampling.BICUBIC,color=(0,0,0))
                        image.save(path)
                    saved[wanted[i]]=relative;i+=1
                if i==len(wanted):break
        if len(saved)!=len(wanted):raise ValueError('Incomplete extraction for '+asset)
        for r in rows:
            manifest.append({'sample_id':r['sample_id'],'frames':[saved[t]for t in r['frame_times']], 'frame_times':r['frame_times'],'split':r['split']})
    manifest.sort(key=lambda r:r['sample_id'])
    (frame_cache/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in manifest))
    return {'samples':len(manifest),'unique_cached_frames':len(list(frame_cache.glob('*.png'))),'size':size,'mode':'RGB','normalization':'uint8, 0..255; encoder normalization deferred'}
