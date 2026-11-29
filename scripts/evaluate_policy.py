"""Evaluate saved test help predictions under declared cost scenarios; no invented predictions."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from intentlens.decision import Costs,decide
p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
rows=[r for r in map(json.loads,Path(a.predictions).read_text().splitlines())if r['task']=='help']
if not rows or any(r['split']!='test'for r in rows):raise ValueError('Need saved test-set help predictions')
if len({r['sample_id']for r in rows})!=len(rows):raise ValueError('Duplicate predictions')
cfg=json.loads(Path(a.config).read_text());results=[]
for fp in cfg['false_intervention_grid']:
 for question in cfg['question_cost_grid']:
  for response in cfg['response_probability_grid']:
   costs=Costs(fp,cfg['missed_help'],question,response)
   for method in ['always_help','always_silent','threshold_0.5','bayes_binary','bayes_three_action']:
    loss=[];actions=[]
    for r in rows:
     prob=r['probabilities'][1];binary=decide(prob,costs,False)['action'];action={'always_help':'OFFER_HELP','always_silent':'STAY_SILENT','threshold_0.5':'OFFER_HELP'if prob>=.5 else'STAY_SILENT','bayes_binary':binary,'bayes_three_action':decide(prob,costs)['action']}[method];actions.append(action)
     base=lambda act:fp*(r['label']==0)if act=='OFFER_HELP'else costs.missed_help*(r['label']==1)
     loss.append(question+(1-response)*base(binary)if action=='ASK_CLARIFICATION'else base(action))
    neg=sum(r['label']==0 for r in rows);pos=len(rows)-neg
    results.append({'method':method,'false_intervention_cost':fp,'question_cost':question,'response_probability':response,'mean_scenario_cost':sum(loss)/len(loss),'false_intervention_rate':sum(act=='OFFER_HELP'and r['label']==0 for r,act in zip(rows,actions))/neg if neg else None,'missed_help_rate':sum(act=='STAY_SILENT'and r['label']==1 for r,act in zip(rows,actions))/pos if pos else None,'clarification_rate':actions.count('ASK_CLARIFICATION')/len(rows),'n':len(rows)})
Path(a.output).write_text(json.dumps({'assumption':'Clarification response perfectly reveals need; not observed user benefit','results':results},indent=2)+'\n')
