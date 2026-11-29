"""Frozen visual encoding and candidate text encoding. Never feeds candidate text to help."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

class FrozenEncoders:
    def __init__(self,vision='google/vit-base-patch16-224-in21k',text='sentence-transformers/all-MiniLM-L6-v2',vision_revision='main',text_revision='main',device='cpu'):
        from transformers import AutoImageProcessor,AutoModel,AutoTokenizer
        self.device=device;self.processor=AutoImageProcessor.from_pretrained(vision,revision=vision_revision,use_fast=False,trust_remote_code=False)
        self.vision=AutoModel.from_pretrained(vision,revision=vision_revision,trust_remote_code=False,use_safetensors=True).eval().to(device)
        self.tokenizer=AutoTokenizer.from_pretrained(text,revision=text_revision,trust_remote_code=False)
        self.text=AutoModel.from_pretrained(text,revision=text_revision,trust_remote_code=False,use_safetensors=True).eval().to(device)
        for model in [self.vision,self.text]:
            for param in model.parameters():param.requires_grad_(False)
        self.provenance={'vision_model':vision,'text_model':text,'vision_revision':self.vision.config._commit_hash,'text_revision':self.text.config._commit_hash}
    @torch.no_grad()
    def images(self,images):
        inputs=self.processor(images=images,return_tensors='pt').to(self.device)
        return self.vision(**inputs).last_hidden_state[:,0].cpu().numpy()
    @torch.no_grad()
    def texts(self,texts):
        inputs=self.tokenizer(texts,padding=True,truncation=True,return_tensors='pt').to(self.device);out=self.text(**inputs).last_hidden_state;mask=inputs['attention_mask'].unsqueeze(-1)
        pooled=(out*mask).sum(1)/mask.sum(1).clamp_min(1);return torch.nn.functional.normalize(pooled,dim=-1).cpu().numpy()

def build_cache(samples_path,frame_dir,output,encoder):
    rows=list(map(json.loads,Path(samples_path).read_text().splitlines()));manifest={r['sample_id']:r for r in map(json.loads,(Path(frame_dir)/'frames.jsonl').read_text().splitlines())};images={};text={};x=[];c=[]
    text_dim=encoder.text.config.hidden_size
    for r in rows:
        paths=manifest[r['sample_id']]['frames'];missing=[p for p in paths if p not in images]
        if missing:
            opened=[]
            for p in missing:
                with Image.open(Path(frame_dir)/p)as im:opened.append(im.convert('RGB'))
            images.update(zip(missing,encoder.images(opened)))
        x.append(np.stack([images[p]for p in paths]));candidate=np.zeros((4,text_dim),dtype=np.float32)
        if r['task']=='intent':
            options=[r['options'][k]for k in 'ABCD'];missing=[t for t in options if t not in text]
            if missing:text.update(zip(missing,encoder.texts(missing)))
            candidate=np.stack([text[t]for t in options])
        c.append(candidate)
    fields={k:np.array([r[k]for r in rows])for k in ['sample_id','video_id','task','label','split','application']}
    np.savez_compressed(output,frames=np.asarray(x),candidates=np.asarray(c),**fields)
    metadata=dict(encoder.provenance,samples_sha256=hashlib.sha256(Path(samples_path).read_bytes()).hexdigest(),frame_manifest_sha256=hashlib.sha256((Path(frame_dir)/'frames.jsonl').read_bytes()).hexdigest(),examples=len(rows))
    Path(str(output)+'.json').write_text(json.dumps(metadata,indent=2)+'\n')
