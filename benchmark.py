import argparse
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
import numpy as np
import pandas as pd
import pywt
from joblib import Parallel, delayed
from sklearn.svm import SVC, OneClassSVM
import hifd as h

METHODS = ['stft','cmor1.5-1.0','mexh']
FS = 50

def magnitude(x, method):
    if method == 'stft':
        return h.stft_magnitude(x)
    freq = np.geomspace(1, 12, 26)
    scales = pywt.frequency2scale(method, freq / FS)
    return abs(pywt.cwt(x, scales, method, sampling_period=1/FS, method='fft')[0])

def image(x, mag, method):
    wide = h.align_stft(mag, len(x)) if method == 'stft' else mag
    return h.to_cnn_input((x + wide) / 2)

def features(q, a, train, method):
    lo, hi = np.percentile(a[train], [1,99])
    scaled = np.clip((a-lo)/max(hi-lo,1e-12),0,1)
    mags = np.stack([magnitude(x,method) for x in scaled])
    cap = max(np.percentile(mags[train],99),1e-12)
    acc = [image(x,np.clip(m/cap,0,1),method) for x,m in zip(scaled,mags)]
    mq = [image(h.minmax(x),h.minmax(magnitude(x,method)),method) for x in q]
    return np.stack([mq,acc],axis=1)

def split(y,test,fold,k,seed):
    rng = np.random.RandomState(10000*fold+100*k+seed)
    pick = rng.choice(np.flatnonzero(~test & (y==1)),k+20,replace=False)
    return pick[:k],pick[k:]

def run(fold,test,y,q,a,method,k,seed,models):
    tr,cal = split(y,test,fold,k,seed)
    X = features(q,a,tr,method)
    flat = X.reshape(len(y),-1)
    rows = []
    for model in models:
        if model == 'AE':
            import ae
            ae.torch.set_num_threads(1)
            net,_ = ae.train_autoencoder(X[tr],seed)
            errors = ae.reconstruction_scores(net,X)
            score = np.mean([(v-v[cal].mean())/(v[cal].std()+1e-12) for v in errors],axis=0)
        elif model == 'OCSVM':
            score = -OneClassSVM(nu=.1).fit(flat[tr]).decision_function(flat)
        elif model in ('SVC','Trees'):
            both = np.r_[tr,np.flatnonzero(~test & (y==0))]
            if model == 'Trees':
                clf = ExtraTreesClassifier(n_estimators=200, class_weight='balanced',random_state=seed)
                score = -clf.fit(flat[both],y[both]).predict_proba(flat)[:,1]
            else:
                clf = SVC(class_weight='balanced').fit(flat[both],y[both])
                score = -clf.decision_function(flat)
        else:
            raise ValueError(model)
        threshold = np.sort(score[cal])[18]
        rows.append(dict(threshold=threshold,fold=fold,K=k,seed=seed,transform=method,model=model,
                         **h.lf_metrics(score[test],y[test],threshold)))
    pd.DataFrame(rows).to_csv(Path("runs")/f"{k}_{seed}_{fold}_{method}.csv",index=False)
    return rows

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--k',type=int,nargs='+',default=[21])
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--models',choices=['AE','OCSVM','SVC','Trees'],nargs='+',default=['AE','OCSVM','SVC','Trees'])
    p.add_argument('--out',default='expanded.csv')
    args = p.parse_args()
    Path("runs").mkdir(exist_ok=True)
    records = h.build_dataset()
    h.validate_dataset(records)
    q = np.stack([r['mqv'] for r in records])
    a = np.stack([np.linalg.norm(r['acc'],axis=0) for r in records])
    y = np.array([int(r['is_fall']) for r in records])
    subjects = [r['subject'] for r in records]
    tasks = (delayed(run)(f,np.isin(subjects,subs),y,q,a,m,k,s,args.models)
             for k in args.k for s in args.seeds for f,subs in enumerate(h.subject_folds(records)) for m in METHODS)
    groups = Parallel(n_jobs=args.jobs,verbose=10)(tasks)
    df = pd.DataFrame(sum(groups,[]))
    df.to_csv(args.out,index=False)
    print(df.groupby(['model','transform'])[['auroc','auprc','recall','specificity','f1']].mean().round(4))
