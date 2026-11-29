import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.features import FrozenEncoders,build_cache
from intentlens.experiment import require_supported_cohort
p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--samples',required=True);p.add_argument('--frames',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
require_supported_cohort(json.loads(Path(a.summary).read_text()))
build_cache(a.samples,a.frames,a.output,FrozenEncoders(device=a.device))
