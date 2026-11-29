"""Small feature-level models; pretrained image/text encoders remain frozen upstream."""
import torch
from torch import nn
from torch.nn import functional as F

class IntentLens(nn.Module):
    def __init__(self, visual_dim=768, text_dim=384, hidden=128, mode='transformer', layers=2, heads=4, dropout=.1, max_frames=32):
        super().__init__()
        if mode not in {'last','mean','transformer'}: raise ValueError('Unknown temporal mode')
        self.spec=dict(visual_dim=visual_dim,text_dim=text_dim,hidden=hidden,mode=mode,layers=layers,heads=heads,dropout=dropout,max_frames=max_frames)
        self.mode=mode; self.project=nn.Linear(visual_dim,hidden); self.drop=nn.Dropout(dropout)
        self.position=nn.Parameter(torch.randn(1,max_frames,hidden)*.02)
        # Construct layers independently, avoiding identically initialised cloned layers.
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(hidden,heads,hidden*4,dropout,batch_first=True,norm_first=True)for _ in range(layers)])if mode=='transformer'else nn.ModuleList()
        self.norm=nn.LayerNorm(hidden); self.behaviour=nn.Linear(hidden,9); self.help=nn.Linear(hidden,2)
        self.candidate=nn.Linear(text_dim,hidden,bias=False); self.intent_query=nn.Linear(hidden,hidden,bias=False)
    def forward(self,frames,candidates=None):
        if frames.ndim!=3 or frames.shape[1]>self.position.shape[1]:raise ValueError('Expected B,T,D with supported sequence length')
        x=self.project(frames)
        if self.mode=='transformer':
            x=x+self.position[:,:x.shape[1]]
            for layer in self.layers:x=layer(x)
        x=x[:,-1]if self.mode=='last'else x.mean(1);x=self.drop(self.norm(x))
        out={'behaviour':self.behaviour(x),'help':self.help(x)}
        if candidates is not None:
            q=F.normalize(self.intent_query(x),dim=-1);k=F.normalize(self.candidate(candidates),dim=-1)
            out['intent']=10*torch.einsum('bd,bkd->bk',q,k)
        return out

def masked_loss(outputs,labels):
    terms=[]
    for task,y in labels.items():
        valid=y>=0
        if valid.any():
            if task not in outputs:raise ValueError('Missing prediction head '+task)
            terms.append(F.cross_entropy(outputs[task][valid],y[valid]))
    if not terms:raise ValueError('Batch has no valid supervision')
    return torch.stack(terms).mean()
