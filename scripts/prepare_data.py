import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.data import prepare
p=argparse.ArgumentParser()
for key in ['data','cache','validation','config','output']:p.add_argument('--'+key,required=True)
a=p.parse_args();print(json.dumps(prepare(**vars(a)),indent=2))
