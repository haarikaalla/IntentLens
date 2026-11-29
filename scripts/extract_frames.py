import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.preprocessing import extract
p=argparse.ArgumentParser();p.add_argument('--samples',required=True);p.add_argument('--media-cache',required=True);p.add_argument('--frame-cache',required=True)
a=p.parse_args();print(json.dumps(extract(a.samples,a.media_cache,a.frame_cache),indent=2))
