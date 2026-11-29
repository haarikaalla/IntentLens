import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.media import run_validation
p=argparse.ArgumentParser();p.add_argument('--evidence',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6)
a=p.parse_args();run_validation(a.evidence,a.cache,a.output,a.workers)
