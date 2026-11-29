"""Held-out scalar temperature scaling and stochastic inference."""
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp,softmax

def fit_temperature(logits,labels):
    z=np.asarray(logits,dtype=float);y=np.asarray(labels,dtype=int)
    if len(y)<2 or len(np.unique(y))<2:raise ValueError('Calibration needs multiple examples and classes')
    if z.ndim!=2 or len(z)!=len(y)or not np.isfinite(z).all()or y.min()<0 or y.max()>=z.shape[1]:raise ValueError('Invalid calibration logits/labels')
    def loss(log_t):
        scaled=z/np.exp(log_t);return float(np.mean(logsumexp(scaled,axis=1)-scaled[np.arange(len(y)),y]))
    result=minimize_scalar(loss,bounds=(-4,4),method='bounded')
    if not result.success:raise ValueError('Temperature fitting failed')
    return float(np.exp(result.x))if result.fun<=loss(0)else 1.

def probabilities(logits,temperature=1.):
    if not np.isfinite(temperature)or temperature<=0:raise ValueError('Temperature must be positive')
    return softmax(np.asarray(logits,dtype=float)/temperature,axis=-1)

@torch.no_grad()
def mc_dropout(model,frames,candidates=None,passes=20):
    if passes<2:raise ValueError('MC dropout requires at least two passes')
    states={m:m.training for m in model.modules()}
    try:
        model.eval()
        # These models contain no batch norm; train mode also enables attention dropout.
        for m in model.modules():
            if isinstance(m,(torch.nn.Dropout,torch.nn.MultiheadAttention,torch.nn.TransformerEncoderLayer)):m.train()
        draws={}
        for _ in range(passes):
            for k,v in model(frames,candidates).items():draws.setdefault(k,[]).append(v.softmax(-1))
        return {k:{'mean':torch.stack(v).mean(0),'variance':torch.stack(v).var(0,unbiased=False)}for k,v in draws.items()}
    finally:
        for m,training in states.items():m.training=training

def ensemble_probabilities(member_probabilities):
    p=np.asarray(member_probabilities,float)
    if p.ndim!=3 or p.shape[0]<2:raise ValueError('Expected at least two ensemble members: M,N,C')
    if not np.isfinite(p).all()or (p<0).any()or not np.allclose(p.sum(-1),1):raise ValueError('Invalid probabilities')
    return {'mean':p.mean(0),'variance':p.var(0)}
