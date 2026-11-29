"""Gated majority/XGBoost baselines for behaviour and help; intent uses candidate scorer."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from intentlens.experiment import require_supported_cohort,check_features
from intentlens.baselines import Majority,fit_classical,engineered_visual_features
from intentlens.metrics import evaluate
p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--features',required=True);p.add_argument('--output',required=True);a=p.parse_args();require_supported_cohort(json.loads(Path(a.summary).read_text()));data=np.load(a.features,allow_pickle=False);check_features(data);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);metrics={};predictions=[]
for task,classes in [('behaviour',9),('help',2)]:
 train=np.flatnonzero((data['split']=='train')&(data['task']==task));test=np.flatnonzero((data['split']=='test')&(data['task']==task))
 if not len(train)or not len(test):raise ValueError('Empty task partition')
 majority=Majority().fit(data['label'][train],classes);model=fit_classical(data['frames'][train],data['label'][train]);model.save_model(str(out/(task+'_xgboost.json')))
 for name,probs in [('majority',majority.predict_proba(len(test))),('xgboost',model.predict_proba(engineered_visual_features(data['frames'][test])))]:
  metrics[task+'_'+name]=evaluate(data['label'][test],probs)
  for i,j in enumerate(test):predictions.append({'sample_id':str(data['sample_id'][j]),'video_id':str(data['video_id'][j]),'task':task,'split':'test','model':name,'label':int(data['label'][j]),'probabilities':probs[i].tolist()})
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in predictions));(out/'config.json').write_text(json.dumps({'seed':2026,'features':'mean, standard deviation, endpoint difference of frozen visual features','intent':'not a global four-class task; evaluate candidate scorer separately'},indent=2)+'\n')
