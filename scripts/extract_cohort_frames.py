"""Cache approved eligible frames with asset-disjoint CPU workers; no model inference."""
import collections,concurrent.futures as cf,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.preprocessing import extract

def main():
 root=Path(__file__).resolve().parents[3];samples=root/'outputs/intentlens/data/splits/cohort60_validated/samples.jsonl';cache=root/'work/phase2/cohort60_frames';cache.mkdir(parents=True,exist_ok=True)
 rows=list(map(json.loads,samples.read_text().splitlines()));assets=sorted({r['asset_id']for r in rows});shards={asset:i%4 for i,asset in enumerate(assets)};start=time.monotonic();results=[]
 with cf.ProcessPoolExecutor(max_workers=4)as pool:
  futures={}
  for i in range(4):
   inp=cache/f'shard{i}_samples.jsonl';inp.write_text(''.join(json.dumps(r)+'\n'for r in rows if shards[r['asset_id']]==i));dest=cache/f'shard{i}'
   futures[pool.submit(extract,inp,root/'work/phase2/cohort60_media',dest)]=i
  for future in cf.as_completed(futures):
   result=future.result();result['shard']=futures[future];results.append(result);print(json.dumps(result),flush=True)
 manifest=[]
 for i in range(4):
  for row in map(json.loads,(cache/f'shard{i}/frames.jsonl').read_text().splitlines()):row['frames']=[f'shard{i}/'+p for p in row['frames']];manifest.append(row)
 manifest.sort(key=lambda r:r['sample_id']);(cache/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in manifest))
 output={'samples':len(manifest),'unique_cached_frames':len({p for r in manifest for p in r['frames']}),'size':[384,384],'mode':'RGB','normalization':'uint8; encoder normalization deferred','workers':4,'elapsed_seconds':time.monotonic()-start,'shards':results}
 (root/'outputs/intentlens/results/cohort60_validation/frame_extraction_summary.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
