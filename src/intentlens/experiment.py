"""Gated, reproducible feature-model experiments with disjoint calibration and test."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from .modeling import IntentLens,masked_loss
from .metrics import evaluate
from .uncertainty import fit_temperature,probabilities
TASKS=['behaviour','intent','help']

def require_supported_cohort(summary):
    if summary.get('support_gates_passed')is not True:
        raise ValueError('TRAINING BLOCKED: verified cohort fails prespecified support gates; review an amended cohort before training.')

def check_features(data):
    required={'frames','candidates','task','label','sample_id','video_id','split','application'}
    if not required<=set(data):raise ValueError('Incomplete feature cache')
    if len(set(data['sample_id']))!=len(data['sample_id']):raise ValueError('Duplicate sample IDs')
    if not np.isfinite(data['frames']).all()or not np.isfinite(data['candidates']).all():raise ValueError('Nonfinite features')
    for g in np.unique(data['video_id']):
        if len(set(data['split'][data['video_id']==g]))!=1:raise ValueError('Recording leakage across partitions')
    if set(data['split'])!={'train','validation','calibration','test'}:raise ValueError('Four nonempty partitions required')

def batch_labels(data,indices,device):
    return {task:torch.tensor(np.where(data['task'][indices]==task,data['label'][indices],-100),device=device,dtype=torch.long)for task in TASKS}

@torch.no_grad()
def infer(model,data,indices,device,batch_size=32):
    model.eval();values={k:[]for k in TASKS}
    for start in range(0,len(indices),batch_size):
        idx=indices[start:start+batch_size];out=model(torch.tensor(data['frames'][idx],device=device,dtype=torch.float32),torch.tensor(data['candidates'][idx],device=device,dtype=torch.float32))
        for task in TASKS:values[task].append(out[task].cpu().numpy())
    return {k:np.concatenate(v)for k,v in values.items()}

def run(data,cfg,out):
    check_features(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);seed=cfg.get('seed',2026);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    device=cfg.get('device','cpu')
    if device=='cuda'and not torch.cuda.is_available():device='cpu'
    spec=dict(visual_dim=data['frames'].shape[-1],text_dim=data['candidates'].shape[-1],**cfg.get('model',{}));model=IntentLens(**spec).to(device)
    training=np.flatnonzero(data['split']=='train');validation=np.flatnonzero(data['split']=='validation');selected=cfg.get('task')
    if selected:
        training=training[data['task'][training]==selected];validation=validation[data['task'][validation]==selected]
    if not len(training)or not len(validation):raise ValueError('Empty training/validation task')
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001),weight_decay=.01);best=float('inf');patience=cfg.get('patience',5);stale=0;history=[];begin=time.perf_counter();rng=np.random.default_rng(seed)
    for epoch in range(cfg.get('epochs',30)):
        model.train();losses=[]
        for idx in np.array_split(rng.permutation(training),max(1,int(np.ceil(len(training)/cfg.get('batch_size',32))))):
            optimizer.zero_grad();output=model(torch.tensor(data['frames'][idx],dtype=torch.float32,device=device),torch.tensor(data['candidates'][idx],dtype=torch.float32,device=device));loss=masked_loss(output,batch_labels(data,idx,device));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
        logits=infer(model,data,validation,device);valid=[]
        for task in TASKS:
            mask=data['task'][validation]==task
            if mask.any():valid.append(float(torch.nn.functional.cross_entropy(torch.tensor(logits[task][mask]),torch.tensor(data['label'][validation][mask],dtype=torch.long))))
        val=float(np.mean(valid));history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_nll':val})
        if val<best:
            best=val;stale=0;torch.save({'state_dict':model.state_dict(),'spec':spec,'seed':seed},out/'model.pt')
        else:stale+=1
        if stale>=patience:break
    checkpoint=torch.load(out/'model.pt',map_location=device,weights_only=True);model.load_state_dict(checkpoint['state_dict']);temperatures={};metrics={};predictions=[]
    for partition in ['calibration','test']:
        idx=np.flatnonzero(data['split']==partition)
        if selected:idx=idx[data['task'][idx]==selected]
        if not len(idx):raise ValueError('Missing '+partition+' examples')
        logits=infer(model,data,idx,device)
        for task in TASKS:
            mask=data['task'][idx]==task
            if not mask.any():continue
            task_idx=idx[mask];z=logits[task][mask];y=data['label'][task_idx]
            if partition=='calibration':temperatures[task]=fit_temperature(z,y)
            else:
                calibrated=probabilities(z,temperatures[task]);plain=probabilities(z);metrics[task]={'uncalibrated':evaluate(y,plain),'calibrated':evaluate(y,calibrated)}
                for i,j in enumerate(task_idx):predictions.append({'sample_id':str(data['sample_id'][j]),'video_id':str(data['video_id'][j]),'application':str(data['application'][j]),'task':task,'split':'test','label':int(y[i]),'logits':z[i].tolist(),'probabilities':calibrated[i].tolist(),'uncalibrated_probabilities':plain[i].tolist()})
    for name,value in [('config.json',cfg),('history.json',history),('temperatures.json',temperatures),('metrics.json',metrics),('engineering.json',{'parameters':sum(p.numel()for p in model.parameters()),'training_and_evaluation_seconds':time.perf_counter()-begin,'device':device,'gpu_peak_bytes':torch.cuda.max_memory_allocated()if device=='cuda'else None})]:
        (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in sorted(predictions,key=lambda r:r['sample_id'])))
    if cfg.get('mlflow_uri'):
        import mlflow
        mlflow.set_tracking_uri(cfg['mlflow_uri']);mlflow.set_experiment('IntentLens')
        with mlflow.start_run():mlflow.log_params({'seed':seed,'mode':spec.get('mode','transformer'),'task':selected or'multitask'});mlflow.log_artifacts(str(out))
    return metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--features',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    require_supported_cohort(json.loads(Path(a.summary).read_text()))
    cfg=json.loads(Path(a.config).read_text());data=np.load(a.features,allow_pickle=False)
    cfg['feature_sha256']=hashlib.sha256(Path(a.features).read_bytes()).hexdigest();cfg['summary_sha256']=hashlib.sha256(Path(a.summary).read_bytes()).hexdigest();run(data,cfg,a.output)
if __name__=='__main__':main()
