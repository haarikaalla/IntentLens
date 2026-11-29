"""Reproduce proposal manifests in a temporary directory and compare exact bytes."""
import hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[3];out=root/'outputs/intentlens/results/cohort_design'
with tempfile.TemporaryDirectory(prefix='intentlens-cohort-')as folder:
 target=Path(folder);shutil.copy(out/'local_interval_validation.jsonl',target/'local_interval_validation.jsonl')
 subprocess.run([sys.executable,str(Path(__file__).with_name('design_cohort.py')),'--data',str(root/'work/guide'),'--evidence',str(root/'outputs/guide_audit_verified.json'),'--output',str(target)],check=True,cwd=root,stdout=subprocess.DEVNULL)
 checks={p.name:p.read_bytes()==(out/p.name).read_bytes()for p in target.iterdir()if p.is_file()and p.name!='local_interval_validation.jsonl'}
 result={'all_identical':all(checks.values()),'files':checks,'method':'Independent temporary regeneration from unchanged annotations and local eligibility evidence; no network'}
 (out/'reproducibility_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
 if not all(checks.values()):raise SystemExit(1)
