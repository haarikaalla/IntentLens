"""Retrospective GUIDE sensitivity and leave-one-application-out analysis."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss

Q, RHO = .25, .8


def plan(score):
    p = np.asarray(score, dtype=float)
    silence, offer = p, 2*(1-p)
    visible = np.argmin([silence, Q+(1-RHO)*np.minimum(silence, offer), offer], axis=0)
    ask_fallback = np.where(silence <= offer, 1, 2)
    return np.choose(visible, [0, ask_fallback, 3])


def loss(code, y):
    y = np.asarray(y)
    return np.choose(code, [y, Q+(1-RHO)*y, Q+(1-RHO)*2*(1-y), 2*(1-y)])


def contrasts(data, model_score, reference_score):
    y = data.y.to_numpy()
    model, ref = plan(model_score), plan(reference_score)
    hybrid = np.where(np.isin(ref, [1, 2]), np.where(model_score <= 2/3, 1, 2), ref)
    a,b,h = loss(model,y),loss(ref,y),loss(hybrid,y)
    result = data[['app','cluster']].assign(
        model=a, baseline=b, hybrid=h, gain=b-a, fallback=b-h,
        visible=h-a, ask=np.isin(model,[1,2]))
    np.testing.assert_allclose(result.gain, result.fallback+result.visible, atol=1e-12)
    return result


def summary(data, name, output):
    metrics=['model','baseline','hybrid','gain','fallback','visible','ask']
    rec=data.groupby('cluster')[metrics]
    vals=rec.mean().to_numpy()
    sizes=rec.size().to_numpy()
    rng=np.random.default_rng(2026)
    indices=rng.integers(0,len(vals),size=(10000,len(vals)))
    result=[]
    for weighting,weights in [('observation',sizes),('recording',np.ones(len(vals)))]:
        point=np.average(vals,weights=weights,axis=0)
        draws=(vals[indices]*weights[indices][...,None]).sum(axis=1)/weights[indices].sum(axis=1)[:,None]
        lows,highs=np.quantile(draws,[.025,.975],axis=0)
        result.append(dict(analysis=name,weighting=weighting,**dict(zip(metrics,point)),
                      **({f'{k}_{limit}':v for limit,z in [('lo',lows),('hi',highs)] for k,v in zip(metrics,z)} if name=='saved_catboost' else {})))
    apps=data.groupby('app')[metrics].mean().join(data.groupby('app').size().rename('rows'))
    apps.to_csv(output/f'{name}_applications.csv')
    result.append(dict(analysis=name,weighting='application',**apps[metrics].mean().to_dict()))
    return result


def rerun(guide, output):
    results=[]
    for label,fields in [('time_count',['time','count']),('time_only',['time'])]:
        scores=np.full(len(guide),np.nan); baseline=scores.copy()
        for app in sorted(guide.app.unique()):
            train=guide.app.ne(app); test=~train
            assert not set(guide.loc[train,'cluster'])&set(guide.loc[test,'cluster'])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=1000))
            model.fit(np.log1p(guide.loc[train,fields]),guide.loc[train,'y'])
            scores[test]=model.predict_proba(np.log1p(guide.loc[test,fields]))[:,1]
            baseline[test]=guide.loc[train,'y'].mean()
        assert np.isfinite(scores).all()
        results.extend(summary(contrasts(guide,scores,baseline),label,output))
        pd.DataFrame(dict(model=[label],brier=[brier_score_loss(guide.y,scores)],baseline_brier=[brier_score_loss(guide.y,baseline)],min_training_prevalence=[baseline.min()], max_training_prevalence=[baseline.max()])).to_csv(output/f'{label}_score.csv',index=False)
    return results


def parse_annotations(records, saved=None):
    raw=pd.DataFrame(records)
    raw=raw.drop_duplicates(['video_id','start_time','end_time'],keep='first')
    raw=raw.loc[raw.end_time.gt(raw.start_time)].reset_index(drop=True)
    raw['idx']=raw.index
    raw['cluster']=raw.video_id
    raw['y']=raw.type.ne('3_no_help').astype(int)
    raw['time']=raw.start_time.astype(float)
    raw['count']=raw.groupby('cluster').time.rank(method='min').astype(int)-1
    raw['app']=raw.cluster.str.extract(r'^(.+?)_[AB]_Task_',expand=False)
    guide=raw[['idx','app','cluster','y','time','count']]
    if saved is not None:
        merged=saved[['idx','app','cluster','y']].merge(
            guide,on=['idx','app','cluster','y'],how='left',validate='one_to_one')
        assert len(saved)==len(guide) and merged[['time','count']].notna().all().all()
    assert len(guide)==974 and guide.cluster.nunique()==118 and guide.app.nunique()==10
    assert guide[['app','time','count']].notna().all().all()
    return guide


def run(archive_path, output):
    output.mkdir(parents=True,exist_ok=True)
    if archive_path.suffix.lower()=='.json':
        guide=parse_annotations(json.loads(archive_path.read_text()))
        pd.DataFrame(rerun(guide,output)).to_csv(output/'robustness_summary.csv',index=False)
        return
    with ZipFile(archive_path) as archive:
        member='02_recovery_state/outputs/oof_guide_causal.csv'
        with archive.open(member) as f:
            raw=pd.read_csv(f)
        annotations=[n for n in archive.namelist() if n.endswith('/3_help_annotations.json')]
        subset=raw[raw.model.str.startswith('CatBoost [')]
        assert subset.groupby('idx').seed.nunique().eq(5).all()
        p=subset.groupby('idx',as_index=False).agg(y=('y','first'),cluster=('cl','first'),p=('p_bwr','mean'),app=('app','first'))
        assert len(p)==974 and p.cluster.nunique()==118 and p.app.nunique()==10
        b=np.repeat(p.y.mean(),len(p))
        c=contrasts(p,p.p.to_numpy(),b)
        np.testing.assert_allclose(c[['gain','fallback','visible']].mean(),[.0232032854209446,.0197125256673511,.0034907597535934],atol=1e-12)
        results=summary(c,'saved_catboost',output)
        if annotations:
            guide=parse_annotations(json.loads(archive.read(annotations[0])),p)
            results+=rerun(guide,output)
        pd.DataFrame(results).to_csv(output/'robustness_summary.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('master_archive',type=Path,help='Master ZIP or pinned GUIDE 3_help_annotations.json')
    ap.add_argument('output_dir',type=Path)
    args=ap.parse_args()
    run(args.master_archive,args.output_dir)
