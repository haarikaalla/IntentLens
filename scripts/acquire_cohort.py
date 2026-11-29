"""Approved cohort only: bounded HTTPS range downloads, local reuse and isolated decode.
No arbitrary URLs, external media references, executables, audio decoding or training.
SHA256 hashes establish reproducibility, not a malware-free guarantee.
"""
import concurrent.futures as cf,hashlib,json,os,re,shutil,sys,time,urllib.parse,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.media import asset_id,validate_asset
HOST='prj-video-intent.s3.ap-northeast-2.amazonaws.com'
CHUNK=8*1024*1024

class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise ValueError('Unexpected redirect refused')

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def check_row(r):
 u=urllib.parse.urlparse(r['url'])
 if u.scheme!='https'or u.hostname!=HOST or u.username or u.password or u.port not in [None,443]or not u.path.startswith('/screens/')or not u.path.endswith('.mp4')or u.query or u.fragment:raise ValueError('URL outside approved media host/path')
 if asset_id(r['url'])!=r['asset_id']or not isinstance(r['bytes'],int)or r['bytes']<=0:raise ValueError('Invalid approved media row')

def check_mp4(path):
 with Path(path).open('rb')as f:header=f.read(12)
 if len(header)<12 or header[4:8]!=b'ftyp':raise ValueError('File does not have expected MP4 signature')

def fetch_part(job):
 r,start,end,part=job;part=Path(part);receipt=part.with_suffix('.json');wanted=end-start+1
 if part.exists()and receipt.exists():
  old=json.loads(receipt.read_text())
  if part.stat().st_size==wanted and digest(part)==old['sha256']:return dict(old,downloaded_bytes=0)
 partial=part.with_suffix('.partial');opener=urllib.request.build_opener(NoRedirect)
 for attempt in range(4):
  try:
   headers={'Accept-Encoding':'identity','User-Agent':'IntentLens-research-validation/0.2'}
   ranged=not(start==0 and end==r['bytes']-1)
   if ranged:headers['Range']=f'bytes={start}-{end}'
   with opener.open(urllib.request.Request(r['url'],headers=headers),timeout=45)as response:
    if response.geturl()!=r['url']:raise ValueError('Unexpected final URL')
    if ranged:
     if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{r["bytes"]}':raise ValueError('Server did not honour exact range')
    elif response.status!=200:raise ValueError('Unexpected whole-file status')
    if int(response.headers.get('Content-Length',-1))!=wanted:raise ValueError('Unexpected Content-Length')
    content_type=response.headers.get('Content-Type','').split(';')[0].lower()
    if content_type not in ['video/mp4','application/octet-stream','binary/octet-stream']:raise ValueError('Unexpected media content type '+content_type)
    h=hashlib.sha256();received=0
    with partial.open('wb')as f:
     while True:
      b=response.read(min(1024*1024,wanted-received+1))
      if not b:break
      received+=len(b)
      if received>wanted:raise ValueError('Response exceeds approved range')
      h.update(b);f.write(b)
    if received!=wanted:raise ValueError('Truncated media response')
    result={'asset_id':r['asset_id'],'start':start,'end':end,'path':str(part),'bytes':received,'etag':response.headers.get('ETag'),'sha256':h.hexdigest(),'attempts':attempt+1,'downloaded_bytes':received}
   partial.replace(part);receipt.write_text(json.dumps(result)+'\n');return result
  except Exception:
   if attempt==3:raise
   time.sleep(2**attempt)

def decode(row,cache):
 return validate_asset(row,cache,allow_download=False)

def main():
 root=Path(__file__).resolve().parents[3];os.chdir(root)
 source=Path('outputs/intentlens/results/cohort_design/candidate_60_balanced_media.json');proposal=json.loads(Path('outputs/intentlens/results/cohort_design/proposal_manifest.json').read_text())
 expected=proposal['artifact_sha256']['results/cohort_design/candidate_60_balanced_media.json']
 if digest(source)!=expected:raise ValueError('Approved manifest hash changed')
 rows=json.loads(source.read_text());cache=Path('work/phase2/cohort60_media');parts=cache/'parts';parts.mkdir(parents=True,exist_ok=True)
 out=Path('outputs/intentlens/results/cohort60_validation');out.mkdir(parents=True,exist_ok=True)
 for r in rows:check_row(r)
 if len({r['asset_id']for r in rows})!=len(rows):raise ValueError('Duplicate assets')
 approval={'scope':'approved 60_balanced acquisition and validation only','manifest_sha256':expected,'assets':len(rows),'media_bytes':sum(r['bytes']for r in rows),'download_workers':12,'decode_workers':4,'chunk_bytes':CHUNK,'restrictions':'HTTPS allowlist, no redirects, exact byte ranges, MP4 signature, local-only decoder, no training','malware_scan':'No antivirus scanner installed; no malware-free claim'}
 (out/'acquisition_config.json').write_text(json.dumps(approval,indent=2)+'\n')
 starttime=time.monotonic();reused=[];downloaded=0;results=[];errors=[];jobs=[];remaining={};finishedparts={};dfutures={}
 # Reuse completed data from prior authorised runs, including files interrupted after download.
 with cf.ProcessPoolExecutor(max_workers=4)as decoder,cf.ThreadPoolExecutor(max_workers=12)as network:
  for r in rows:
   key=r['asset_id'];target=cache/(key+'.mp4')
   if not target.exists():
    for old in [Path('work/phase2/pilot_media'),Path('work/phase2/media')]:
     candidate=old/(key+'.mp4')
     if candidate.exists()and candidate.stat().st_size==r['bytes']:
      receipt=old/(key+'.json')
      if receipt.exists():
       prior=json.loads(receipt.read_text())
       if prior.get('sha256')and digest(candidate)!=prior['sha256']:raise ValueError('Prior media checksum changed')
      check_mp4(candidate);os.link(candidate,target);reused.append(key)
      if receipt.exists()and prior.get('complete'):
       for suffix in ['.json','.times']:
        item=old/(key+suffix)
        if item.exists():shutil.copy2(item,cache/item.name)
      break
   if target.exists()and target.stat().st_size==r['bytes']:
    check_mp4(target);dfutures[decoder.submit(decode,r,str(cache))]=r;continue
   chunks=[]
   for index,b in enumerate(range(0,r['bytes'],CHUNK)):
    p=parts/(key+f'.{index:04d}.part');chunks.append((r,b,min(b+CHUNK,r['bytes'])-1,str(p)))
   remaining[key]=len(chunks);finishedparts[key]=[];jobs.extend(chunks)
  # Interleave large files' chunks with small files; no one slow connection owns a whole full video.
  jobs.sort(key=lambda j:(j[1]//CHUNK,j[0]['kind']!='full',j[0]['asset_id']))
  nfutures={network.submit(fetch_part,j):j for j in jobs};lastlog=0
  while nfutures or dfutures:
   done,_=cf.wait(list(nfutures)+list(dfutures),timeout=2,return_when=cf.FIRST_COMPLETED)
   for future in done:
    if future in nfutures:
     r,b,e,path=nfutures.pop(future);key=r['asset_id']
     try:part=future.result();finishedparts[key].append(part);downloaded+=part['downloaded_bytes']
     except Exception as exc:errors.append({'asset_id':key,'stage':'download','start':b,'error':str(exc)})
     remaining[key]-=1
     if remaining[key]==0 and not any(x['asset_id']==key for x in errors):
      pp=sorted(finishedparts[key],key=lambda x:x['start']);etags={x['etag']for x in pp}
      if len(etags)!=1:errors.append({'asset_id':key,'stage':'assemble','error':'Inconsistent ETag across ranges'});continue
      assembled=cache/(key+'.assembling')
      with assembled.open('wb')as dest:
       for p in pp:
        with Path(p['path']).open('rb')as f:shutil.copyfileobj(f,dest,1024*1024)
      if assembled.stat().st_size!=r['bytes']:raise ValueError('Assembly byte mismatch')
      check_mp4(assembled);assembled.replace(cache/(key+'.mp4'))
      # Remove only transient successful range chunks; raw media and provenance remain.
      for p in pp:Path(p['path']).unlink()
      dfutures[decoder.submit(decode,r,str(cache))]=r
    else:
     r=dfutures.pop(future)
     try:result=future.result();results.append(result)
     except Exception as exc:errors.append({'asset_id':r['asset_id'],'stage':'decode','error':str(exc)})
   now=time.monotonic()
   if now-lastlog>=15 or not(nfutures or dfutures):
    state={'elapsed_seconds':round(now-starttime,1),'assets_validated':len(results),'assets_total':len(rows),'reused_assets':len(reused),'downloaded_MB':round(downloaded/1e6,2),'network_MBps':round(downloaded/max(now-starttime,1)/1e6,2),'pending_parts':len(nfutures),'pending_decodes':len(dfutures),'errors':len(errors),'video_streams_ok':sum(x.get('eligible_stream',False)for x in results)}
    (out/'progress.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state),flush=True);lastlog=now
  (out/'media_validation.json').write_text(json.dumps({'assets':sorted(results,key=lambda r:r['asset_id']),'elapsed_seconds':time.monotonic()-starttime,'download_errors':errors,'reused_asset_ids':reused},indent=2)+'\n')
 if errors or len(results)!=len(rows)or any(not r.get('complete')for r in results):raise SystemExit('Incomplete acquisition/validation; inspect errors and rerun to reuse completed files')
if __name__=='__main__':main()
