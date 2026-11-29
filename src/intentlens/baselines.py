"""Training-only majority and classical visual feature baselines."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

class Majority:
    def fit(self,y,classes):
        counts=np.bincount(np.asarray(y,int),minlength=classes)
        if not counts.sum():raise ValueError('Empty training labels')
        self.classes=classes;self.label=int(counts.argmax());return self
    def predict_proba(self,n):
        p=np.zeros((n,self.classes));p[:,self.label]=1.;return p

def engineered_visual_features(frames):
    x=np.asarray(frames)
    if x.ndim!=3:raise ValueError('Expected N,T,D frozen visual features')
    return np.concatenate([x.mean(1),x.std(1),x[:,-1]-x[:,0]],axis=1)

def fit_classical(frames,y,seed=2026):
    from xgboost import XGBClassifier
    y=np.asarray(y,int)
    if not np.array_equal(np.unique(y),np.arange(y.max()+1)):raise ValueError('Classical baseline requires every class in training')
    model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,subsample=1,colsample_bytree=1,n_jobs=2,random_state=seed)
    model.fit(engineered_visual_features(frames),y);return model
