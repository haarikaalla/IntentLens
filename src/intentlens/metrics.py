"""Evaluation utilities with explicit undefined metrics and discrete risk-coverage convention."""
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,log_loss,roc_auc_score,average_precision_score

def evaluate(y,probabilities,bins=5):
    y=np.asarray(y,int);p=np.asarray(probabilities,float)
    if not len(y)or p.ndim!=2 or len(p)!=len(y):raise ValueError('Empty/mismatched predictions')
    if not np.isfinite(p).all()or (p<0).any()or not np.allclose(p.sum(1),1):raise ValueError('Invalid probabilities')
    pred=p.argmax(1);confidence=p.max(1);correct=(pred==y);ece=0.;reliability=[]
    for i in range(bins):
        mask=(confidence>=i/bins)&((confidence<(i+1)/bins)if i<bins-1 else(confidence<=1))
        n=int(mask.sum());acc=float(correct[mask].mean())if n else None;conf=float(confidence[mask].mean())if n else None
        if n:ece+=n/len(y)*abs(acc-conf)
        reliability.append({'lower':i/bins,'upper':(i+1)/bins,'n':n,'accuracy':acc,'confidence':conf})
    order=np.argsort(-confidence,kind='stable');risk=np.cumsum(~correct[order])/np.arange(1,len(y)+1)
    result={'n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=list(range(p.shape[1])),average='macro',zero_division=0),'nll':log_loss(y,p,labels=list(range(p.shape[1]))),'brier':float(np.mean((p[:,1]-y)**2))if p.shape[1]==2 else float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1))),'ece':ece,'reliability':reliability,'classification_report':classification_report(y,pred,labels=list(range(p.shape[1])),output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y,pred,labels=list(range(p.shape[1]))).tolist(),'risk_coverage':{'coverage':(np.arange(1,len(y)+1)/len(y)).tolist(),'risk':risk.tolist()},'aurc_discrete_mean_prefix_risk':float(risk.mean())}
    if p.shape[1]==2:result.update(auroc=roc_auc_score(y,p[:,1])if len(np.unique(y))==2 else None,average_precision=average_precision_score(y,p[:,1])if len(np.unique(y))==2 else None)
    return result

def recording_bootstrap(y,p,groups,metric,repeats=2000,seed=2026):
    y=np.asarray(y);p=np.asarray(p);groups=np.asarray(groups);unique=np.unique(groups);rng=np.random.default_rng(seed);values=[];undefined=0
    if len(unique)<2:raise ValueError('Need at least two recording groups')
    for _ in range(repeats):
        idx=np.concatenate([np.flatnonzero(groups==g)for g in rng.choice(unique,len(unique),replace=True)])
        value=metric(y[idx],p[idx])
        if value is None or not np.isfinite(value):undefined+=1
        else:values.append(value)
    return {'interval_95':np.percentile(values,[2.5,97.5]).tolist()if values else None,'valid_resamples':len(values),'undefined_resamples':undefined,'unit':'recording, not participant'}
