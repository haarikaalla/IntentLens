"""Resumable media acquisition and full video-stream validation.

Uses only publisher manifest URLs. Audio is never decoded. Timestamps are kept
in the original media time base: do not shift the first video frame to zero.
"""
import array, concurrent.futures, hashlib, json, os, time, urllib.request
from pathlib import Path
import av

def asset_id(url):
    return hashlib.sha256(url.encode()).hexdigest()[:24]

def validate_asset(row, cache, allow_download=True):
    cache = Path(cache)
    key = asset_id(row['url'])
    target = cache / (key + '.mp4')
    receipt = cache / (key + '.json')
    times_path = cache / (key + '.times')
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old.get('complete') and target.exists() and target.stat().st_size == old['bytes'] and (not old.get('video_frames') or times_path.exists()):
            digest = hashlib.sha256()
            with target.open('rb') as existing:
                for chunk in iter(lambda: existing.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() == old.get('sha256'):
                return old
    result = {'asset_id': key, 'url': row['url'], 'video_id': row['video_id'],
              'expected_bytes': row['bytes'], 'decoder': av.__version__, 'complete': False}
    try:
        if not target.exists() or target.stat().st_size != row['bytes']:
            if not allow_download:
                raise ValueError('Local media is absent or differs from approved byte count')
            partial = target.with_suffix('.partial')
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(row['url'], timeout=60) as response, partial.open('wb') as f:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                    if partial.stat().st_size != row['bytes']:
                        raise ValueError('Downloaded byte count differs from audited Content-Length')
                    partial.replace(target)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
        digest = hashlib.sha256()
        with target.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        result.update(bytes=target.stat().st_size, sha256=digest.hexdigest())
        with av.open(str(target), format='mov', options={'enable_drefs':'0', 'use_absolute_path':'0', 'protocol_whitelist':'file'}) as container:
            result['stream_types'] = [s.type for s in container.streams]
            result['container_duration'] = container.duration / av.time_base if container.duration is not None else None
            if not container.streams.video:
                result.update(complete=True, eligible_stream=False, reason='no_video_stream', video_frames=0)
            else:
                stream = container.streams.video[0]
                stream.thread_count = 1
                times = array.array('d')
                missing_pts = 0
                for frame in container.decode(stream):
                    if frame.time is None:
                        missing_pts += 1
                    else:
                        times.append(frame.time)
                monotonic = all(b >= a for a,b in zip(times,times[1:]))
                with times_path.open('wb') as f:
                    times.tofile(f)
                result.update(complete=True, video_frames=len(times), missing_pts=missing_pts,
                              width=stream.width, height=stream.height, monotonic=monotonic,
                              first_time=times[0] if times else None, last_time=times[-1] if times else None,
                              timestamp_format='native float64; byte order ' + __import__('sys').byteorder,
                              eligible_stream=len(times)>0 and missing_pts==0 and monotonic,
                              reason='ok' if len(times)>0 and missing_pts==0 and monotonic else 'invalid_video_timestamps')
    except Exception as error:
        result.update(reason='download_or_decode_error', error=type(error).__name__ + ': ' + str(error))
    tmp = receipt.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2)+'\n')
    tmp.replace(receipt)
    return result

def run_validation(evidence, cache, output, workers=6):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    rows=json.loads(Path(evidence).read_text())['media_checks']
    results=[]
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(validate_asset,row,cache) for row in rows]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            r=future.result();results.append(r)
            if i%25==0 or i==len(rows):
                print(json.dumps({'done':i,'total':len(rows),'elapsed_seconds':round(time.monotonic()-start),
                      'video_stream_ok':sum(x.get('eligible_stream',False) for x in results),
                      'no_video':sum(x.get('reason')=='no_video_stream' for x in results),
                      'errors':sum(not x.get('complete') for x in results)}),flush=True)
    results.sort(key=lambda r:r['asset_id'])
    Path(output).write_text(json.dumps({'assets':results,'elapsed_seconds':time.monotonic()-start},indent=2)+'\n')
